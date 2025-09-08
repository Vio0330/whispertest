import os
import json
import logging
import threading
import time
import torch
import ctranslate2
from huggingface_hub import snapshot_download

from whisper_live.transcriber.transcriber_faster_whisper import WhisperModel
from whisper_live.backend.base import ServeClientBase

logger = logging.getLogger(__name__)


class ServeClientFasterWhisper(ServeClientBase):
    SINGLE_MODEL = None
    SINGLE_MODEL_LOCK = threading.Lock()

    def __init__(
        self,
        websocket,
        task="transcribe",
        device=None,
        language=None,
        client_uid=None,
        model="small.en",
        initial_prompt=None,
        vad_parameters=None,
        use_vad=True,
        single_model=False,
        send_last_n_segments=10,
        no_speech_thresh=0.45,
        clip_audio=False,
        same_output_threshold=7,
        cache_path="~/.cache/whisper-live/",
        translation_queue=None,
    ):
        """
        Initialize a ServeClient instance.
        The Whisper model is initialized based on the client's language and device availability.
        The transcription thread is started upon initialization. A "SERVER_READY" message is sent
        to the client to indicate that the server is ready.

        Args:
            websocket (WebSocket): The WebSocket connection for the client.
            task (str, optional): The task type, e.g., "transcribe". Defaults to "transcribe".
            device (str, optional): The device type for Whisper, "cuda" or "cpu". Defaults to None.
            language (str, optional): The language for transcription. Defaults to None.
            client_uid (str, optional): A unique identifier for the client. Defaults to None.
            model (str, optional): The whisper model size. Defaults to 'small.en'
            initial_prompt (str, optional): Prompt for whisper inference. Defaults to None.
            single_model (bool, optional): Whether to instantiate a new model for each client connection. Defaults to False.
            send_last_n_segments (int, optional): Number of most recent segments to send to the client. Defaults to 10.
            no_speech_thresh (float, optional): Segments with no speech probability above this threshold will be discarded. Defaults to 0.45.
            clip_audio (bool, optional): Whether to clip audio with no valid segments. Defaults to False.
            same_output_threshold (int, optional): Number of repeated outputs before considering it as a valid segment. Defaults to 10.

        """
        logger.info(f"ServeClientFasterWhisper 초기화 시작 - UID: {client_uid}")
        logger.debug(f"  모델: {model}")
        logger.debug(f"  언어: {language}")
        logger.debug(f"  태스크: {task}")
        logger.debug(f"  VAD 사용: {use_vad}")
        logger.debug(f"  단일 모델 모드: {single_model}")
        
        super().__init__(
            client_uid,
            websocket,
            send_last_n_segments,
            no_speech_thresh,
            clip_audio,
            same_output_threshold,
            translation_queue
        )
        self.cache_path = cache_path
        self.model_sizes = [
            "tiny", "tiny.en", "base", "base.en", "small", "small.en",
            "medium", "medium.en", "large-v2", "large-v3", "distil-small.en",
            "distil-medium.en", "distil-large-v2", "distil-large-v3",
            "large-v3-turbo", "turbo"
        ]

        self.model_size_or_path = model
        self.language = "en" if self.model_size_or_path.endswith("en") else language
        self.task = task
        self.initial_prompt = initial_prompt
        self.vad_parameters = vad_parameters or {
            "onset": 0.15,  # 더 민감한 음성 감지
            "offset": 0.1,  # 빠른 음성 종료 감지
            "min_speech_duration_ms": 100,  # 최소 음성 지속 시간 단축
            "max_speech_duration_s": float("inf"),
            "min_silence_duration_ms": 300,  # 침묵 구간 감지 시간 단축
            "speech_pad_ms": 100  # 음성 전후 패딩 최소화
        }

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device 선택: {device}")
        
        if device == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            self.compute_type = "float16" if major >= 7 else "float32"
            logger.info(f"CUDA 디바이스 발견 - Compute type: {self.compute_type}")
        else:
            self.compute_type = "int8"
            logger.info(f"CPU 디바이스 사용 - Compute type: {self.compute_type}")

        if self.model_size_or_path is None:
            logger.warning("모델 경로가 지정되지 않음 - 초기화 중단")
            return
        logger.info(f"Device={device}, Precision={self.compute_type} 사용")
    
        try:
            if single_model:
                logger.info("단일 모델 모드 활성화")
                if ServeClientFasterWhisper.SINGLE_MODEL is None:
                    logger.info("단일 모델 최초 생성 중...")
                    self.create_model(device)
                    ServeClientFasterWhisper.SINGLE_MODEL = self.transcriber
                    logger.info("단일 모델 생성 완료")
                else:
                    logger.info("기존 단일 모델 재사용")
                    self.transcriber = ServeClientFasterWhisper.SINGLE_MODEL
            else:
                logger.info("개별 모델 생성 중...")
                self.create_model(device)
                logger.info("개별 모델 생성 완료")
        except Exception as e:
            logger.error(f"모델 로드 실패: {e}", exc_info=True)
            self.websocket.send(json.dumps({
                "uid": self.client_uid,
                "status": "ERROR",
                "message": f"Failed to load model: {str(self.model_size_or_path)}"
            }))
            self.websocket.close()
            return

        self.use_vad = use_vad

        # threading - daemon 스레드로 설정
        logger.info("음성 인식 스레드 시작 준비...")
        self.trans_thread = threading.Thread(target=self.speech_to_text, daemon=True)
        self.trans_thread.start()
        logger.info("음성 인식 스레드 시작 완료")
        self.websocket.send(
            json.dumps(
                {
                    "uid": self.client_uid,
                    "message": self.SERVER_READY,
                    "backend": "faster_whisper"
                }
            )
        )
        logger.info(f"ServeClientFasterWhisper 초기화 완료 - SERVER_READY 메시지 전송 (UID: {client_uid})")

    def create_model(self, device):
        """
        Instantiates a new model, sets it as the transcriber. If model is a huggingface model_id
        then it is automatically converted to ctranslate2(faster_whisper) format.
        """
        logger.info(f"create_model 호출 - 모델: {self.model_size_or_path}")
        model_ref = self.model_size_or_path

        if model_ref in self.model_sizes:
            logger.info(f"표준 모델 크기 사용: {model_ref}")
            model_to_load = model_ref
        else:
            logger.info(f"커스텀 모델 경로 확인 중: {model_ref}")
            if os.path.isdir(model_ref) and ctranslate2.contains_model(model_ref):
                logger.info(f"로컬 CTranslate2 모델 발견: {model_ref}")
                model_to_load = model_ref
            else:
                logger.info(f"Hugging Face에서 모델 다운로드 시작: {model_ref}")
                local_snapshot = snapshot_download(
                    repo_id = model_ref,
                    repo_type = "model",
                )
                logger.info(f"다운로드 완료: {local_snapshot}")
                if ctranslate2.contains_model(local_snapshot):
                    logger.info("CTranslate2 형식 모델 확인")
                    model_to_load = local_snapshot
                else:
                    logger.info("CTranslate2 형식으로 변환 필요")
                    cache_root = os.path.expanduser(os.path.join(self.cache_path, "whisper-ct2-models/"))
                    os.makedirs(cache_root, exist_ok=True)
                    safe_name = model_ref.replace("/", "--")
                    ct2_dir = os.path.join(cache_root, safe_name)

                    if not ctranslate2.contains_model(ct2_dir):
                        logger.info(f"CTranslate2 형식으로 변환 시작: '{model_ref}' -> {ct2_dir}")
                        ct2_converter = ctranslate2.converters.TransformersConverter(
                            local_snapshot, 
                            copy_files=["tokenizer.json", "preprocessor_config.json"]
                        )
                        ct2_converter.convert(
                            output_dir=ct2_dir,
                            quantization=self.compute_type,
                            force=False,  # skip if already up-to-date
                        )
                        logger.info("변환 완료")
                    else:
                        logger.info(f"기존 변환된 모델 사용: {ct2_dir}")
                    model_to_load = ct2_dir

        logger.info(f"WhisperModel 인스턴스 생성 시작: {model_to_load}")
        logger.info(f"  Device: {device}")
        logger.info(f"  Compute type: {self.compute_type}")
        
        self.transcriber = WhisperModel(
            model_to_load,
            device=device,
            compute_type=self.compute_type,
            local_files_only=False,
        )
        logger.info("WhisperModel 인스턴스 생성 완료")

    def set_language(self, info):
        """
        Updates the language attribute based on the detected language information.

        Args:
            info (object): An object containing the detected language and its probability. This object
                        must have at least two attributes: `language`, a string indicating the detected
                        language, and `language_probability`, a float representing the confidence level
                        of the language detection.
        """
        if info.language_probability > 0.5:
            self.language = info.language
            logger.info(f"언어 감지: {self.language} (확률: {info.language_probability:.2f})")
            self.websocket.send(json.dumps(
                {"uid": self.client_uid, "language": self.language, "language_prob": info.language_probability}))

    def transcribe_audio(self, input_sample):
        logger.debug(f"음성 인식 시작 - 샘플 크기: {len(input_sample) if input_sample is not None else 0}")
        """
        Transcribes the provided audio sample using the configured transcriber instance.

        If the language has not been set, it updates the session's language based on the transcription
        information.

        Args:
            input_sample (np.array): The audio chunk to be transcribed. This should be a NumPy
                                    array representing the audio data.

        Returns:
            The transcription result from the transcriber. The exact format of this result
            depends on the implementation of the `transcriber.transcribe` method but typically
            includes the transcribed text.
        """
        if ServeClientFasterWhisper.SINGLE_MODEL:
            ServeClientFasterWhisper.SINGLE_MODEL_LOCK.acquire()
        result, info = self.transcriber.transcribe(
            input_sample,
            initial_prompt=self.initial_prompt,
            language=self.language,
            task=self.task,
            vad_filter=self.use_vad,
            vad_parameters=self.vad_parameters if self.use_vad else None,
            compression_ratio_threshold=3.0,
            log_prob_threshold=-1.5,
            no_speech_threshold=0.6,
            word_timestamps=False,
            condition_on_previous_text=False,
            beam_size=1)  # beam_size를 1로 설정하여 속도 향상
        if ServeClientFasterWhisper.SINGLE_MODEL:
            ServeClientFasterWhisper.SINGLE_MODEL_LOCK.release()

        if self.language is None and info is not None:
            self.set_language(info)
        return result

    def handle_transcription_output(self, result, duration):
        """
        Handle the transcription output, updating the transcript and sending data to the client.

        Args:
            result (str): The result from whisper inference i.e. the list of segments.
            duration (float): Duration of the transcribed audio chunk.
        """
        segments = []
        if len(result):
            self.t_start = None
            last_segment = self.update_segments(result, duration)
            segments = self.prepare_segments(last_segment)

        if len(segments):
            self.send_transcription_to_client(segments)
