import json
import logging
import threading
import time
import queue
import numpy as np
from collections import deque

logger = logging.getLogger(__name__)


# TranscriptManager 클래스 추가 - 메모리 효율적 transcript 관리
class TranscriptManager:
    """전사 결과 관리 클래스 - 메모리 효율적"""
    def __init__(self, max_segments=50):
        self.max_segments = max_segments
        self.segments = deque(maxlen=max_segments)
        self.lock = threading.Lock()
        
    def add_segment(self, segment):
        with self.lock:
            # 중복 체크
            if self.segments and len(self.segments) > 0:
                last_seg = self.segments[-1]
                if hasattr(segment, 'text') and hasattr(last_seg, 'text'):
                    if segment.text == last_seg.text:
                        return
                elif isinstance(segment, dict) and isinstance(last_seg, dict):
                    if segment.get('text') == last_seg.get('text'):
                        return
            self.segments.append(segment)
            
    def get_recent_segments(self, n=10):
        with self.lock:
            return list(self.segments)[-n:] if len(self.segments) > n else list(self.segments)
            
    def get_full_transcript(self):
        with self.lock:
            texts = []
            for seg in self.segments:
                if hasattr(seg, 'text'):
                    texts.append(seg.text)
                elif isinstance(seg, dict) and 'text' in seg:
                    texts.append(seg['text'])
            return " ".join(texts)
    
    def clear(self):
        with self.lock:
            self.segments.clear()


class ServeClientBase(object):
    RATE = 16000
    SERVER_READY = "SERVER_READY"
    DISCONNECT = "DISCONNECT"

    client_uid: str
    """A unique identifier for the client."""
    websocket: object
    """The WebSocket connection for the client."""
    send_last_n_segments: int
    """Number of most recent segments to send to the client."""
    no_speech_thresh: float
    """Segments with no speech probability above this threshold will be discarded."""
    clip_audio: bool
    """Whether to clip audio with no valid segments."""
    same_output_threshold: int
    """Number of repeated outputs before considering it as a valid segment."""

    def __init__(
        self,
        client_uid,
        websocket,
        send_last_n_segments=10,
        no_speech_thresh=0.45,
        clip_audio=False,
        same_output_threshold=10,
        translation_queue=None,
    ):
        self.client_uid = client_uid
        self.websocket = websocket
        self.send_last_n_segments = send_last_n_segments
        self.no_speech_thresh = no_speech_thresh
        self.clip_audio = clip_audio
        self.same_output_threshold = same_output_threshold

        self.frames = b""
        self.timestamp_offset = 0.0
        self.frames_np = None
        self.frames_offset = 0.0
        self.text = []
        self.current_out = ""
        self.prev_out = ""
        self.exit = False
        self.same_output_count = 0
        self.transcript = []  # 기존 호환성 유지
        self.end_time_for_same_output = None
        self.translation_queue = translation_queue
        
        
        # TranscriptManager 추가
        self.transcript_manager = TranscriptManager(max_segments=50)
        
        # 처리 간격 제어 추가 - 제거하여 즉시 처리
        self.last_process_time = time.time()
        self.min_process_interval = 0  # 즉시 처리하도록 변경

        # threading
        self.lock = threading.Lock()

    def speech_to_text(self):
        """
        Process an audio stream in an infinite loop, continuously transcribing the speech.

        This method continuously receives audio frames, performs real-time transcription, and sends
        transcribed segments to the client via a WebSocket connection.

        If the client's language is not detected, it waits for 30 seconds of audio input to make a language prediction.
        It utilizes the Whisper ASR model to transcribe the audio, continuously processing and streaming results. Segments
        are sent to the client in real-time, and a history of segments is maintained to provide context.

        Raises:
            Exception: If there is an issue with audio processing or WebSocket communication.

        """
        while True:
            if self.exit:
                logging.info("Exiting speech to text thread")
                break

            if self.frames_np is None:
                continue

            if self.clip_audio:
                self.clip_audio_if_no_valid_segment()

            input_bytes, duration = self.get_audio_chunk_for_processing()
            if duration < 0.3:  # 0.3초로 더 단축하여 실시간성 향상
                time.sleep(0.02)  # 0.02초로 단축하여 빠른 재시도
                continue
            try:
                input_sample = input_bytes.copy()
                result = self.transcribe_audio(input_sample)

                if result is None or self.language is None:
                    # 정적 처리 개선 - 즉시 타임스탬프 업데이트
                    self.timestamp_offset += duration
                    time.sleep(0.1)  # 0.1초로 단축하여 빠른 재시도
                    continue
                
                # 전사 결과 처리
                self.handle_transcription_output(result, duration)

            except Exception as e:
                logging.error(f"[ERROR]: Failed to transcribe audio chunk: {e}")
                time.sleep(0.01)

    def transcribe_audio(self):
        raise NotImplementedError

    def handle_transcription_output(self, result, duration):
        raise NotImplementedError
    
    def format_segment(self, start, end, text, completed=False):
        """
        Formats a transcription segment with precise start and end times alongside the transcribed text.

        Args:
            start (float): The start time of the transcription segment in seconds.
            end (float): The end time of the transcription segment in seconds.
            text (str): The transcribed text corresponding to the segment.

        Returns:
            dict: A dictionary representing the formatted transcription segment, including
                'start' and 'end' times as strings with three decimal places and the 'text'
                of the transcription.
        """
        return {
            'start': "{:.3f}".format(start),
            'end': "{:.3f}".format(end),
            'text': text,
            'completed': completed
        }

    def add_frames(self, frame_np):
        """
        최적화된 add_frames 메서드 - 메모리 효율적 버퍼 관리
        
        30초로 제한하고 70%만 유지하여 부드러운 전환과 메모리 효율성 확보
        
        Args:
            frame_np (numpy.ndarray): The audio frame data as a NumPy array.
        """
        with self.lock:  # with문 사용으로 안전한 lock 관리
            # 버퍼 초기화
            if self.frames_np is None:
                self.frames_np = frame_np.copy()
            else:
                self.frames_np = np.concatenate((self.frames_np, frame_np), axis=0)
                
                # 15초로 제한 (더 짧게하여 빠른 처리)
                max_samples = int(15 * self.RATE)
                if len(self.frames_np) > max_samples:
                    # 80%만 유지 (더 많이 유지)
                    keep_samples = int(max_samples * 0.8)
                    remove_samples = len(self.frames_np) - keep_samples
                    
                    self.frames_np = self.frames_np[remove_samples:]
                    self.frames_offset += remove_samples / self.RATE
                    
                    # timestamp 동기화
                    if self.timestamp_offset < self.frames_offset:
                        self.timestamp_offset = self.frames_offset

    def clip_audio_if_no_valid_segment(self):
        """
        Update the timestamp offset based on audio buffer status.
        Clip audio if the current chunk exceeds 30 seconds, this basically implies that
        no valid segment for the last 30 seconds from whisper
        """
        with self.lock:
            current_samples = self.frames_np[int((self.timestamp_offset - self.frames_offset)*self.RATE):].shape[0]
            if current_samples > 30 * self.RATE:
                # 가장 최근 25초만 유지하고 나머지는 제거 (겹침 방지)
                keep_duration = 25  # 25초 유지
                total_duration = self.frames_np.shape[0] / self.RATE
                remove_duration = total_duration - keep_duration
                
                if remove_duration > 0:
                    remove_samples = int(remove_duration * self.RATE)
                    self.frames_np = self.frames_np[remove_samples:]
                    self.frames_offset += remove_duration
                    # timestamp_offset은 변경하지 않음 - 연속적인 처리 유지

    def get_audio_chunk_for_processing(self):
        """
        Retrieves the next chunk of audio data for processing based on the current offsets.

        Calculates which part of the audio data should be processed next, based on
        the difference between the current timestamp offset and the frame's offset, scaled by
        the audio sample rate (RATE). It then returns this chunk of audio data along with its
        duration in seconds.

        Returns:
            tuple: A tuple containing:
                - input_bytes (np.ndarray): The next chunk of audio data to be processed.
                - duration (float): The duration of the audio chunk in seconds.
        """
        with self.lock:
            samples_take = max(0, (self.timestamp_offset - self.frames_offset) * self.RATE)
            input_bytes = self.frames_np[int(samples_take):].copy()
        duration = input_bytes.shape[0] / self.RATE
        return input_bytes, duration

    def prepare_segments(self, last_segment=None):
        """
        Prepares the segments of transcribed text to be sent to the client.
        
        TranscriptManager를 사용하여 메모리 효율적으로 관리

        Args:
            last_segment (str, optional): The most recent segment of transcribed text to be added
                                          to the list of segments. Defaults to None.

        Returns:
            list: A list of transcribed text segments to be sent to the client.
        """
        # TranscriptManager 사용
        segments = self.transcript_manager.get_recent_segments(self.send_last_n_segments)
        
        if last_segment is not None:
            segments = segments + [last_segment]
        return segments

    def get_audio_chunk_duration(self, input_bytes):
        """
        Calculates the duration of the provided audio chunk.

        Args:
            input_bytes (numpy.ndarray): The audio chunk for which to calculate the duration.

        Returns:
            float: The duration of the audio chunk in seconds.
        """
        return input_bytes.shape[0] / self.RATE

    def send_transcription_to_client(self, segments):
        """
        Sends the specified transcription segments to the client over the websocket connection.

        This method formats the transcription segments into a JSON object and attempts to send
        this object to the client. If an error occurs during the send operation, it logs the error.

        Returns:
            segments (list): A list of transcription segments to be sent to the client.
        """
        try:
            self.websocket.send(
                json.dumps({
                    "uid": self.client_uid,
                    "segments": segments,
                })
            )
        except Exception as e:
            logging.error(f"[ERROR]: Sending data to client: {e}")

    def disconnect(self):
        """
        Notify the client of disconnection and send a disconnect message.

        This method sends a disconnect message to the client via the WebSocket connection to notify them
        that the transcription service is disconnecting gracefully.

        """
        self.websocket.send(json.dumps({
            "uid": self.client_uid,
            "message": self.DISCONNECT
        }))

    def cleanup(self):
        """
        Perform cleanup tasks before exiting the transcription service.

        This method performs necessary cleanup tasks, including stopping the transcription thread, marking
        the exit flag to indicate the transcription thread should exit gracefully, and destroying resources
        associated with the transcription process.

        """
        logging.info("Cleaning up.")
        self.exit = True
        # TranscriptManager 정리
        if hasattr(self, 'transcript_manager'):
            self.transcript_manager.clear()
        # 버퍼 정리
        with self.lock:
            self.frames_np = None
            self.frames_offset = 0.0
            self.timestamp_offset = 0.0
    
    def get_segment_no_speech_prob(self, segment):
        return getattr(segment, "no_speech_prob", 0)

    def get_segment_start(self, segment):
        return getattr(segment, "start", getattr(segment, "start_ts", 0))

    def get_segment_end(self, segment):
        return getattr(segment, "end", getattr(segment, "end_ts", 0))

    def update_segments(self, segments, duration):
        """
        Processes the segments from Whisper and updates the transcript.
        Uses helper methods to account for differences between backends.
        
        Args:
            segments (list): List of segments returned by the transcriber.
            duration (float): Duration of the current audio chunk.
        
        Returns:
            dict or None: The last processed segment (if any).
        """
        offset = None
        self.current_out = ''
        last_segment = None

        # Process complete segments only if there are more than one
        # and if the last segment's no_speech_prob is below the threshold.
        if len(segments) > 1 and self.get_segment_no_speech_prob(segments[-1]) <= self.no_speech_thresh:
            for s in segments[:-1]:
                text_ = s.text
                self.text.append(text_)
                with self.lock:
                    start = self.timestamp_offset + self.get_segment_start(s)
                    end = self.timestamp_offset + min(duration, self.get_segment_end(s))
                if start >= end:
                    continue
                if self.get_segment_no_speech_prob(s) > self.no_speech_thresh:
                    continue
                completed_segment = self.format_segment(start, end, text_, completed=True)
                self.transcript.append(completed_segment)
                # TranscriptManager에도 추가
                self.transcript_manager.add_segment(completed_segment)

                if self.translation_queue:
                    try:
                        self.translation_queue.put(completed_segment.copy(), timeout=0.1)
                    except queue.Full:
                        logging.warning("Translation queue is full, skipping segment")
                offset = min(duration, self.get_segment_end(s))

        # Process the last segment if its no_speech_prob is acceptable.
        if self.get_segment_no_speech_prob(segments[-1]) <= self.no_speech_thresh:
            self.current_out += segments[-1].text
            with self.lock:
                last_segment = self.format_segment(
                    self.timestamp_offset + self.get_segment_start(segments[-1]),
                    self.timestamp_offset + min(duration, self.get_segment_end(segments[-1])),
                    self.current_out,
                    completed=False
                )

        # Handle repeated output logic.
        if self.current_out.strip() == self.prev_out.strip() and self.current_out != '':
            self.same_output_count += 1

            # if we remove the audio because of same output on the nth reptition we might remove the 
            # audio thats not yet transcribed so, capturing the time when it was repeated for the first time
            if self.end_time_for_same_output is None:
                self.end_time_for_same_output = self.get_segment_end(segments[-1])
            time.sleep(0.1)  # wait briefly for any new voice activity
        else:
            self.same_output_count = 0
            self.end_time_for_same_output = None

        # If the same incomplete segment is repeated too many times,
        # append it to the transcript and update the offset.
        if self.same_output_count > self.same_output_threshold:
            if not self.text or self.text[-1].strip().lower() != self.current_out.strip().lower():
                self.text.append(self.current_out)
                with self.lock:
                    completed_segment = self.format_segment(
                        self.timestamp_offset,
                        self.timestamp_offset + min(duration, self.end_time_for_same_output),
                        self.current_out,
                        completed=True
                    )
                    self.transcript.append(completed_segment)
                    # TranscriptManager에도 추가
                    self.transcript_manager.add_segment(completed_segment)

                    if self.translation_queue:
                        try:
                            self.translation_queue.put(completed_segment.copy(), timeout=0.1)
                        except queue.Full:
                            logging.warning("Translation queue is full, skipping segment")

            self.current_out = ''
            offset = min(duration, self.end_time_for_same_output)
            self.same_output_count = 0
            last_segment = None
            self.end_time_for_same_output = None
        else:
            self.prev_out = self.current_out

        if offset is not None:
            with self.lock:
                self.timestamp_offset += offset

        return last_segment
    
    def should_process(self):
        """처리 간격 체크 - 너무 자주 처리하지 않도록 제어"""
        current_time = time.time()
        if current_time - self.last_process_time >= self.min_process_interval:
            self.last_process_time = current_time
            return True
        return False
