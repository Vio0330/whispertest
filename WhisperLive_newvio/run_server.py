import argparse
import os
import logging
import sys

# 로깅 설정 - INFO 레벨로 변경하여 중요한 정보만 표시
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',  # 간소화된 포맷
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('whisper_server.log')
    ]
)

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logger.info("=" * 80)
    logger.info("WhisperLive Server 시작 중...")
    logger.info("=" * 80)
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', '-p',
                        type=int,
                        default=9090,
                        help="Websocket port to run the server on.")
    parser.add_argument('--backend', '-b',
                        type=str,
                        default='faster_whisper',
                        help='Backends from ["tensorrt", "faster_whisper", "openvino"]')
    parser.add_argument('--faster_whisper_custom_model_path', '-fw',
                        type=str, default=None,
                        help="Custom Faster Whisper Model")
    parser.add_argument('--trt_model_path', '-trt',
                        type=str,
                        default=None,
                        help='Whisper TensorRT model path')
    parser.add_argument('--trt_multilingual', '-m',
                        action="store_true",
                        help='Boolean only for TensorRT model. True if multilingual.')
    parser.add_argument('--trt_py_session',
                        action="store_true",
                        help='Boolean only for TensorRT model. Use python session or cpp session, By default uses Cpp.')
    parser.add_argument('--omp_num_threads', '-omp',
                        type=int,
                        default=1,
                        help="Number of threads to use for OpenMP")
    parser.add_argument('--no_single_model', '-nsm',
                        action='store_true',
                        help='Set this if every connection should instantiate its own model. Only relevant for custom model, passed using -trt or -fw.')
    parser.add_argument('--max_clients',
                        type=int,
                        default=4,
                        help='Maximum clients supported by the server.')
    parser.add_argument('--max_connection_time',
                        type=int,
                        default=300,
                        help='Path to cache the converted ctranslate2 models.')
    parser.add_argument('--cache_path', '-c',
                        type=str,
                        default="~/.cache/whisper-live/",
                        help='Path to cache the converted ctranslate2 models.')
    args = parser.parse_args()
    logger.info(f"Arguments 파싱 완료: {args}")

    if args.backend == "tensorrt":
        logger.info("TensorRT 백엔드 선택됨")
        if args.trt_model_path is None:
            logger.error("TensorRT 모델 경로가 제공되지 않음")
            raise ValueError("Please Provide a valid tensorrt model path")
        logger.info(f"TensorRT 모델 경로: {args.trt_model_path}")

    if "OMP_NUM_THREADS" not in os.environ:
        logger.info(f"OMP_NUM_THREADS 설정: {args.omp_num_threads}")
        os.environ["OMP_NUM_THREADS"] = str(args.omp_num_threads)
    else:
        logger.info(f"기존 OMP_NUM_THREADS 사용: {os.environ['OMP_NUM_THREADS']}")

    logger.info("TranscriptionServer 모듈 임포트 중...")
    from whisper_live.server import TranscriptionServer
    logger.info("TranscriptionServer 모듈 임포트 완료")
    
    logger.info("TranscriptionServer 인스턴스 생성 중...")
    server = TranscriptionServer()
    logger.info("TranscriptionServer 인스턴스 생성 완료")
    logger.info(f"서버 시작 중...")
    logger.info(f"  Host: 0.0.0.0")
    logger.info(f"  Port: {args.port}")
    logger.info(f"  Backend: {args.backend}")
    logger.info(f"  Max clients: {args.max_clients}")
    logger.info(f"  Max connection time: {args.max_connection_time}초")
    logger.info(f"  Cache path: {args.cache_path}")
    logger.info(f"  Single model: {not args.no_single_model}")
    
    try:
        server.run(
            "0.0.0.0",
            port=args.port,
            backend=args.backend,
            faster_whisper_custom_model_path=args.faster_whisper_custom_model_path,
            whisper_tensorrt_path=args.trt_model_path,
            trt_multilingual=args.trt_multilingual,
            trt_py_session=args.trt_py_session,
            single_model=not args.no_single_model,
            max_clients=args.max_clients,
            max_connection_time=args.max_connection_time,
            cache_path=args.cache_path
        )
    except KeyboardInterrupt:
        logger.info("서버가 사용자에 의해 중단됨 (Ctrl+C)")
    except Exception as e:
        logger.error(f"서버 실행 중 오류 발생: {e}", exc_info=True)
        raise
