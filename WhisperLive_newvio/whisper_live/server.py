import os
import time
import threading
import queue
import json
import functools
import logging
from enum import Enum
from typing import List, Optional

import numpy as np
from websockets.sync.server import serve
from websockets.exceptions import ConnectionClosed
from whisper_live.vad import VoiceActivityDetector
from whisper_live.backend.base import ServeClientBase

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # DEBUG 대신 INFO 사용

class ClientManager:
    def __init__(self, max_clients=4, max_connection_time=600):
        """
        Initializes the ClientManager with specified limits on client connections and connection durations.

        Args:
            max_clients (int, optional): The maximum number of simultaneous client connections allowed. Defaults to 4.
            max_connection_time (int, optional): The maximum duration (in seconds) a client can stay connected. Defaults
                                                 to 600 seconds (10 minutes).
        """
        self.clients = {}
        self.start_times = {}
        self.max_clients = max_clients
        self.max_connection_time = max_connection_time

    def add_client(self, websocket, client):
        """
        Adds a client and their connection start time to the tracking dictionaries.

        Args:
            websocket: The websocket associated with the client to add.
            client: The client object to be added and tracked.
        """
        self.clients[websocket] = client
        self.start_times[websocket] = time.time()

    def get_client(self, websocket):
        """
        Retrieves a client associated with the given websocket.

        Args:
            websocket: The websocket associated with the client to retrieve.

        Returns:
            The client object if found, False otherwise.
        """
        if websocket in self.clients:
            return self.clients[websocket]
        return False

    def remove_client(self, websocket):
        """
        Removes a client and their connection start time from the tracking dictionaries. Performs cleanup on the
        client if necessary.

        Args:
            websocket: The websocket associated with the client to be removed.
        """
        client = self.clients.pop(websocket, None)
        if client:
            client.cleanup()
            # 메모리 정리 강화
            if hasattr(client, 'frames_np'):
                client.frames_np = None
            if hasattr(client, 'transcript_manager'):
                client.transcript_manager.clear()
            del client
        self.start_times.pop(websocket, None)

    def get_wait_time(self):
        """
        Calculates the estimated wait time for new clients based on the remaining connection times of current clients.

        Returns:
            The estimated wait time in minutes for new clients to connect. Returns 0 if there are available slots.
        """
        wait_time = None
        for start_time in self.start_times.values():
            current_client_time_remaining = self.max_connection_time - (time.time() - start_time)
            if wait_time is None or current_client_time_remaining < wait_time:
                wait_time = current_client_time_remaining
        return wait_time / 60 if wait_time is not None else 0

    def is_server_full(self, websocket, options):
        """
        Checks if the server is at its maximum client capacity and sends a wait message to the client if necessary.

        Args:
            websocket: The websocket of the client attempting to connect.
            options: A dictionary of options that may include the client's unique identifier.

        Returns:
            True if the server is full, False otherwise.
        """
        if len(self.clients) >= self.max_clients:
            wait_time = self.get_wait_time()
            response = {"uid": options["uid"], "status": "WAIT", "message": wait_time}
            websocket.send(json.dumps(response))
            return True
        return False

    def is_client_timeout(self, websocket):
        """
        Checks if a client has exceeded the maximum allowed connection time and disconnects them if so, issuing a warning.

        Args:
            websocket: The websocket associated with the client to check.

        Returns:
            True if the client's connection time has exceeded the maximum limit, False otherwise.
        """
        elapsed_time = time.time() - self.start_times[websocket]
        if elapsed_time >= self.max_connection_time:
            self.clients[websocket].disconnect()
            logging.warning(f"Client with uid '{self.clients[websocket].client_uid}' disconnected due to overtime.")
            return True
        return False


class BackendType(Enum):
    FASTER_WHISPER = "faster_whisper"
    TENSORRT = "tensorrt"
    OPENVINO = "openvino"

    @staticmethod
    def valid_types() -> List[str]:
        return [backend_type.value for backend_type in BackendType]

    @staticmethod
    def is_valid(backend: str) -> bool:
        return backend in BackendType.valid_types()

    def is_faster_whisper(self) -> bool:
        return self == BackendType.FASTER_WHISPER

    def is_tensorrt(self) -> bool:
        return self == BackendType.TENSORRT
    
    def is_openvino(self) -> bool:
        return self == BackendType.OPENVINO


class TranscriptionServer:
    RATE = 16000

    def __init__(self):
        logger.info("TranscriptionServer 초기화 시작")
        self.client_manager = None
        self.no_voice_activity_chunks = 0
        self.use_vad = True
        self.single_model = False
        logger.info("TranscriptionServer 초기화 완료")

    def initialize_client(
        self, websocket, options, faster_whisper_custom_model_path,
        whisper_tensorrt_path, trt_multilingual, trt_py_session=False,
    ):
        client_uid = options.get('uid', 'unknown')
        logger.info(f"클라이언트 연결: {client_uid[:8]}... | 모델: {options.get('model', 'unknown')} | 언어: {options.get('language', 'auto')}")
        client: Optional[ServeClientBase] = None

        # Check if client wants translation
        enable_translation = options.get("enable_translation", False)
        
        # Create translation queue if translation is enabled
        translation_queue = None
        translation_client = None
        translation_thread = None
        
        if enable_translation:
            target_language = options.get("target_language", "fr")
            logger.info(f"번역 활성화 - 대상 언어: {target_language}")
            translation_queue = queue.Queue()
            logger.debug("ServeClientTranslation 임포트 중...")
            from whisper_live.backend.translation_backend import ServeClientTranslation
            logger.debug("ServeClientTranslation 임포트 완료")
            translation_client = ServeClientTranslation(
                client_uid=options["uid"],
                websocket=websocket,
                translation_queue=translation_queue,
                target_language=target_language,
                send_last_n_segments=options.get("send_last_n_segments", 10)
            )
            
            # Start translation thread
            translation_thread = threading.Thread(
                target=translation_client.speech_to_text,
                daemon=True
            )
            translation_thread.start()
            
            logging.info(f"Translation enabled for client {options['uid']} with target language: {target_language}")

        if self.backend.is_tensorrt():
            try:
                logger.info("TensorRT 백엔드 초기화 시작")
                from whisper_live.backend.trt_backend import ServeClientTensorRT
                client = ServeClientTensorRT(
                    websocket,
                    multilingual=trt_multilingual,
                    language=options["language"],
                    task=options["task"],
                    client_uid=options["uid"],
                    model=whisper_tensorrt_path,
                    single_model=self.single_model,
                    use_py_session=trt_py_session,
                    send_last_n_segments=options.get("send_last_n_segments", 10),
                    no_speech_thresh=options.get("no_speech_thresh", 0.45),
                    clip_audio=options.get("clip_audio", False),
                    same_output_threshold=options.get("same_output_threshold", 10),
                )
                logging.info("Running TensorRT backend.")
            except Exception as e:
                logging.error(f"TensorRT-LLM not supported: {e}")
                self.client_uid = options["uid"]
                websocket.send(json.dumps({
                    "uid": self.client_uid,
                    "status": "WARNING",
                    "message": "TensorRT-LLM not supported on Server yet. "
                               "Reverting to available backend: 'faster_whisper'"
                }))
                self.backend = BackendType.FASTER_WHISPER
        
        if self.backend.is_openvino():
            try:
                logger.info("OpenVINO 백엔드 초기화 시작")
                from whisper_live.backend.openvino_backend import ServeClientOpenVINO
                client = ServeClientOpenVINO(
                    websocket,
                    language=options["language"],
                    task=options["task"],
                    client_uid=options["uid"],
                    model=options["model"],
                    single_model=self.single_model,
                    send_last_n_segments=options.get("send_last_n_segments", 10),
                    no_speech_thresh=options.get("no_speech_thresh", 0.45),
                    clip_audio=options.get("clip_audio", False),
                    same_output_threshold=options.get("same_output_threshold", 10),
                )
                logging.info("Running OpenVINO backend.")
            except Exception as e:
                logging.error(f"OpenVINO not supported: {e}")
                self.backend = BackendType.FASTER_WHISPER
                self.client_uid = options["uid"]
                websocket.send(json.dumps({
                    "uid": self.client_uid,
                    "status": "WARNING",
                    "message": "OpenVINO not supported on Server yet. "
                                "Reverting to available backend: 'faster_whisper'"
                }))

        try:
            if self.backend.is_faster_whisper():
                logger.info("Faster Whisper 백엔드 초기화 시작")
                logger.debug("ServeClientFasterWhisper 임포트 중...")
                from whisper_live.backend.faster_whisper_backend import ServeClientFasterWhisper
                logger.debug("ServeClientFasterWhisper 임포트 완료")
                # model is of the form namespace/repo_name and not a filesystem path
                if faster_whisper_custom_model_path is not None:
                    logger.info(f"커스텀 모델 사용: {faster_whisper_custom_model_path}")
                    options["model"] = faster_whisper_custom_model_path
                logger.debug("ServeClientFasterWhisper 인스턴스 생성 중...")
                client = ServeClientFasterWhisper(
                    websocket,
                    language=options["language"],
                    task=options["task"],
                    client_uid=options["uid"],
                    model=options["model"],
                    initial_prompt=options.get("initial_prompt"),
                    vad_parameters=options.get("vad_parameters"),
                    use_vad=self.use_vad,
                    single_model=self.single_model,
                    send_last_n_segments=options.get("send_last_n_segments", 10),
                    no_speech_thresh=options.get("no_speech_thresh", 0.45),
                    clip_audio=options.get("clip_audio", False),
                    same_output_threshold=options.get("same_output_threshold", 10),
                    cache_path=self.cache_path,
                    translation_queue=translation_queue
                )

                logger.info("Faster Whisper 백엔드 실행 준비 완료")
        except Exception as e:
            logger.error(f"백엔드 초기화 실패: {e}", exc_info=True)
            return

        if client is None:
            raise ValueError(f"Backend type {self.backend.value} not recognised or not handled.")

        if translation_client:
            client.translation_client = translation_client
            client.translation_thread = translation_thread

        self.client_manager.add_client(websocket, client)
        logger.info(f"클라이언트 {options.get('uid', 'unknown')} 초기화 완료")

    def get_audio_from_websocket(self, websocket):
        """
        Receives audio buffer from websocket and creates a numpy array out of it.

        Args:
            websocket: The websocket to receive audio from.

        Returns:
            A numpy array containing the audio.
        """
        frame_data = websocket.recv()
        if frame_data == b"END_OF_AUDIO":
            return False
        return np.frombuffer(frame_data, dtype=np.float32)

    def handle_new_connection(self, websocket, faster_whisper_custom_model_path,
                              whisper_tensorrt_path, trt_multilingual, trt_py_session=False):
        try:
            logger.info("새 클라이언트 연결 처리 시작")
            logger.debug(f"Websocket 정보: {websocket}")
            logger.debug("클라이언트로부터 옵션 수신 대기 중...")
            options = websocket.recv()
            logger.debug(f"수신된 원시 옵션: {options[:200] if len(options) > 200 else options}")
            options = json.loads(options)
            logger.info(f"클라이언트 옵션 파싱 완료 - UID: {options.get('uid', 'unknown')}")

            self.use_vad = options.get('use_vad')
            logger.info(f"VAD 사용 여부: {self.use_vad}")
            
            if self.client_manager.is_server_full(websocket, options):
                logger.warning("서버가 가득 참 - 클라이언트 연결 거부")
                websocket.close()
                return False  # Indicates that the connection should not continue

            if self.backend.is_tensorrt():
                logger.debug("TensorRT용 VAD 디텍터 생성 중...")
                self.vad_detector = VoiceActivityDetector(frame_rate=self.RATE)
                logger.debug("VAD 디텍터 생성 완료")
            
            logger.debug("클라이언트 초기화 호출 중...")
            self.initialize_client(websocket, options, faster_whisper_custom_model_path,
                                   whisper_tensorrt_path, trt_multilingual, trt_py_session=trt_py_session)
            logger.info("새 연결 처리 성공")
            return True
        except json.JSONDecodeError as e:
            logger.error(f"클라이언트 JSON 디코딩 실패: {e}")
            return False
        except ConnectionClosed:
            logger.info("클라이언트가 연결을 닫음")
            return False
        except Exception as e:
            logger.error(f"새 연결 초기화 중 오류: {str(e)}", exc_info=True)
            return False

    def process_audio_frames(self, websocket):
        frame_np = self.get_audio_from_websocket(websocket)
        client = self.client_manager.get_client(websocket)
        if frame_np is False:
            logger.info("오디오 스트림 종료 신호 수신 (END_OF_AUDIO)")
            if self.backend.is_tensorrt():
                client.set_eos(True)
            return False

        if self.backend.is_tensorrt():
            voice_active = self.voice_activity(websocket, frame_np)
            if voice_active:
                self.no_voice_activity_chunks = 0
                client.set_eos(False)
            if self.use_vad and not voice_active:
                return True
        
        # 처리 간격 체크 제거 - 모든 프레임 즉시 처리
        # if hasattr(client, 'should_process'):
        #     if not client.should_process():
        #         # 아직 처리할 시간이 아니면 프레임만 추가
        #         client.add_frames(frame_np)
        #         return True

        # 프레임 추가 로그 제거 (너무 빈번함)
        client.add_frames(frame_np)
        return True

    def recv_audio(self,
                   websocket,   
                   backend: BackendType = BackendType.FASTER_WHISPER,
                   faster_whisper_custom_model_path=None,
                   whisper_tensorrt_path=None,
                   trt_multilingual=False,
                   trt_py_session=False):
        """
        Receive audio chunks from a client in an infinite loop.

        Continuously receives audio frames from a connected client
        over a WebSocket connection. It processes the audio frames using a
        voice activity detection (VAD) model to determine if they contain speech
        or not. If the audio frame contains speech, it is added to the client's
        audio data for ASR.
        If the maximum number of clients is reached, the method sends a
        "WAIT" status to the client, indicating that they should wait
        until a slot is available.
        If a client's connection exceeds the maximum allowed time, it will
        be disconnected, and the client's resources will be cleaned up.

        Args:
            websocket (WebSocket): The WebSocket connection for the client.
            backend (str): The backend to run the server with.
            faster_whisper_custom_model_path (str): path to custom faster whisper model.
            whisper_tensorrt_path (str): Required for tensorrt backend.
            trt_multilingual(bool): Only used for tensorrt, True if multilingual model.

        Raises:
            Exception: If there is an error during the audio frame processing.
        """
        logger.info(f"recv_audio 시작 - 백엔드: {backend.value if hasattr(backend, 'value') else backend}")
        self.backend = backend
        
        # 새 연결 처리
        if not self.handle_new_connection(websocket, faster_whisper_custom_model_path,
                                          whisper_tensorrt_path, trt_multilingual, trt_py_session=trt_py_session):
            logger.warning("연결 처리 실패 - recv_audio 종료")
            return

        try:
            logger.info("오디오 수신 루프 시작")
            frame_count = 0
            while not self.client_manager.is_client_timeout(websocket):
                frame_count += 1
                if frame_count % 500 == 0:  # 500 프레임마다만 로그 (약 10초)
                    logger.info(f"프레임 처리중: {frame_count} (약 {frame_count*0.02:.1f}초)")
                    
                if not self.process_audio_frames(websocket):
                    logger.info(f"오디오 종료: 총 {frame_count} 프레임 ({frame_count*0.02:.1f}초)")
                    break
        except ConnectionClosed:
            logger.info("클라이언트가 연결을 닫음 (recv_audio)")
        except Exception as e:
            logger.error(f"recv_audio에서 예상치 못한 오류: {str(e)}", exc_info=True)
        finally:
            logger.info("클라이언트 정리 시작")
            if self.client_manager.get_client(websocket):
                self.cleanup(websocket)
                websocket.close()
            # 메모리 해제 강화
            try:
                del websocket
                pass  # 메모리 해제
            except:
                pass

    def run(self,
            host,
            port=9090,
            backend="tensorrt",
            faster_whisper_custom_model_path=None,
            whisper_tensorrt_path=None,
            trt_multilingual=False,
            trt_py_session=False,
            single_model=False,
            max_clients=4,
            max_connection_time=600,
            cache_path="~/.cache/whisper-live/"):
        """
        Run the transcription server.

        Args:
            host (str): The host address to bind the server.
            port (int): The port number to bind the server.
        """
        logger.info("=" * 80)
        logger.info(f"TranscriptionServer.run() 시작")
        logger.info(f"  Host: {host}:{port}")
        logger.info(f"  Backend: {backend}")
        logger.info(f"  Max clients: {max_clients}")
        logger.info(f"  Single model: {single_model}")
        logger.info("=" * 80)
        
        self.cache_path = cache_path
        logger.debug("ClientManager 생성 중...")
        self.client_manager = ClientManager(max_clients, max_connection_time)
        logger.debug("ClientManager 생성 완료")
        if faster_whisper_custom_model_path is not None:
            logger.info(f"커스텀 Faster Whisper 모델 경로 확인: {faster_whisper_custom_model_path}")
            if not os.path.exists(faster_whisper_custom_model_path):
                logger.error(f"커스텀 Faster Whisper 모델을 찾을 수 없음: {faster_whisper_custom_model_path}")
                raise ValueError(f"Custom faster_whisper model '{faster_whisper_custom_model_path}' is not a valid path.")
            logger.info("커스텀 Faster Whisper 모델 경로 확인 완료")
            
        if whisper_tensorrt_path is not None:
            logger.info(f"TensorRT 모델 경로 확인: {whisper_tensorrt_path}")
            if not os.path.exists(whisper_tensorrt_path):
                logger.error(f"TensorRT 모델을 찾을 수 없음: {whisper_tensorrt_path}")
                raise ValueError(f"TensorRT model '{whisper_tensorrt_path}' is not a valid path.")
            logger.info("TensorRT 모델 경로 확인 완료")
        if single_model:
            if faster_whisper_custom_model_path or whisper_tensorrt_path:
                logging.info("Custom model option was provided. Switching to single model mode.")
                self.single_model = True
                # TODO: load model initially
            else:
                logging.info("Single model mode currently only works with custom models.")
        if not BackendType.is_valid(backend):
            logger.error(f"유효하지 않은 백엔드 타입: {backend}")
            raise ValueError(f"{backend} is not a valid backend type. Choose backend from {BackendType.valid_types()}")
        
        logger.info(f"WebSocket 서버 시작 준비 중... ({host}:{port})")
        with serve(
            functools.partial(
                self.recv_audio,
                backend=BackendType(backend),
                faster_whisper_custom_model_path=faster_whisper_custom_model_path,
                whisper_tensorrt_path=whisper_tensorrt_path,
                trt_multilingual=trt_multilingual,
                trt_py_session=trt_py_session,
            ),
            host,
            port
        ) as server:
            logger.info(f"\n{'='*80}")
            logger.info(f"WebSocket 서버가 {host}:{port}에서 실행 중")
            logger.info(f"클라이언트 연결 대기 중...")
            logger.info(f"{'='*80}\n")
            server.serve_forever()

    def voice_activity(self, websocket, frame_np):
        """
        Evaluates the voice activity in a given audio frame and manages the state of voice activity detection.

        This method uses the configured voice activity detection (VAD) model to assess whether the given audio frame
        contains speech. If the VAD model detects no voice activity for more than three consecutive frames,
        it sets an end-of-speech (EOS) flag for the associated client. This method aims to efficiently manage
        speech detection to improve subsequent processing steps.

        Args:
            websocket: The websocket associated with the current client. Used to retrieve the client object
                    from the client manager for state management.
            frame_np (numpy.ndarray): The audio frame to be analyzed. This should be a NumPy array containing
                                    the audio data for the current frame.

        Returns:
            bool: True if voice activity is detected in the current frame, False otherwise. When returning False
                after detecting no voice activity for more than three consecutive frames, it also triggers the
                end-of-speech (EOS) flag for the client.
        """
        if not self.vad_detector(frame_np):
            self.no_voice_activity_chunks += 1
            if self.no_voice_activity_chunks > 3:
                client = self.client_manager.get_client(websocket)
                if not client.eos:
                    client.set_eos(True)
                time.sleep(0.1)    # Sleep 100m; wait some voice activity.
            return False
        return True

    def cleanup(self, websocket):
        """
        Cleans up resources associated with a given client's websocket.
        메모리 정리 강화

        Args:
            websocket: The websocket associated with the client to be cleaned up.
        """
        client = self.client_manager.get_client(websocket)
        if client:
            if hasattr(client, 'translation_client') and client.translation_client:
                client.translation_client.cleanup()
                
            # Wait for translation thread to finish
            if hasattr(client, 'translation_thread') and client.translation_thread:
                client.translation_thread.join(timeout=2.0)
            
            # 메모리 정리 강화
            if hasattr(client, 'transcript_manager'):
                client.transcript_manager.clear()
            if hasattr(client, 'frames_np'):
                client.frames_np = None
                
            self.client_manager.remove_client(websocket)
