from whisper_live.client import TranscriptionClient

client = TranscriptionClient(
    host='3.38.191.101',  # EC2 서버 IP
    port=8000,            # EC2 서버 포트
    lang='ko',
    model='large-v2',       # v3보다 v2가 환각 적음
    use_vad=True,        # VAD 비활성화
    no_speech_thresh=0.6, # OpenAI 권장값
    send_last_n_segments=0  # 이전 컨텍스트 사용 안함 (환각 방지)
)

print('서버 연결 중...')
try:
    client()  # 마이크 실시간 전사 시작
except KeyboardInterrupt:
    print("\n전사 종료")
except Exception as e:
    print(f"오류 발생: {e}")