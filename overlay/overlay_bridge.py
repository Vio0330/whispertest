#!/usr/bin/env python3
"""
GUI와 Electron 오버레이 간의 브리지 모듈
"""

import socket
import json
import threading
import time
import subprocess
import os
import signal
import platform
import sys
import pathlib
import shutil
from pathlib import Path

def resource_path(*p):
    """PyInstaller 패키지 내 리소스 경로 또는 개발 환경 경로 반환"""
    base = getattr(sys, "_MEIPASS", pathlib.Path(__file__).resolve().parent)
    return os.path.join(base, *p)

def exe_dir_path(*p):
    """실행파일(또는 번들된 exe) 기준 상대 경로"""
    # PyInstaller onefile: sys.executable 의 디렉토리
    base = Path(sys.executable).resolve().parent
    return str(base.joinpath(*p))

def find_packaged_app(root_dir):
    """패키지된 .app 자동 검색"""
    print(f"   - 검색 디렉토리: {root_dir}")
    print(f"   - 디렉토리 존재: {os.path.isdir(root_dir)}")
    
    cand = []
    if os.path.isdir(root_dir):
        contents = os.listdir(root_dir)
        print(f"   - 디렉토리 내용: {contents}")
        
        for name in contents:
            if name.lower().endswith(".app"):
                # .app 이름에서 .app 확장자 제거하고 실행파일명으로 사용
                exec_name = name[:-4]
                exec_path = os.path.join(root_dir, name, "Contents", "MacOS", exec_name)
                print(f"   - 후보 .app: {name} -> 실행파일: {exec_path}")
                print(f"   - 실행파일 존재: {os.path.exists(exec_path)}")
                if os.path.exists(exec_path):
                    cand.append(exec_path)
    else:
        print(f"   - 디렉토리를 찾을 수 없음")
    
    result = cand[0] if cand else None
    print(f"   - 최종 선택: {result}")
    return result

class OverlayBridge:
    def __init__(self):
        self.overlay_process = None
        self.socket_port = 12345
        self.socket_server = None
        self.is_running = False
        self.current_dir = Path(__file__).parent
        
        # 디버깅 정보 출력
        print(f"🔧 [OVERLAY_DEBUG] 시스템 정보:")
        print(f"   - Python 아키텍처: {platform.machine()}")
        print(f"   - Python 버전: {sys.version}")
        print(f"   - 현재 디렉토리: {self.current_dir}")
        print(f"   - 작업 디렉토리: {os.getcwd()}")
        
        # Node.js와 npm 확인
        try:
            node_result = subprocess.run(['node', '--version'], capture_output=True, text=True, timeout=5)
            npm_result = subprocess.run(['npm', '--version'], capture_output=True, text=True, timeout=5)
            print(f"   - Node.js 버전: {node_result.stdout.strip() if node_result.returncode == 0 else 'NOT FOUND'}")
            print(f"   - npm 버전: {npm_result.stdout.strip() if npm_result.returncode == 0 else 'NOT FOUND'}")
        except Exception as e:
            print(f"   - Node.js/npm 확인 실패: {e}")
            
        # package.json 확인
        package_json = self.current_dir / 'package.json'
        if package_json.exists():
            print(f"   - package.json 존재: ✅")
            try:
                with open(package_json, 'r') as f:
                    pkg_data = json.load(f)
                    print(f"   - Electron 버전: {pkg_data.get('dependencies', {}).get('electron', pkg_data.get('devDependencies', {}).get('electron', 'NOT FOUND'))}")
            except Exception as e:
                print(f"   - package.json 읽기 실패: {e}")
        else:
            print(f"   - package.json 존재: ❌ ({package_json})")
            
        # node_modules 확인
        node_modules = self.current_dir / 'node_modules'
        if node_modules.exists():
            electron_path = node_modules / 'electron' / 'dist' / 'Electron.app' / 'Contents' / 'MacOS' / 'Electron'
            if electron_path.exists():
                print(f"   - Electron 실행파일 존재: ✅")
                try:
                    file_result = subprocess.run(['file', str(electron_path)], capture_output=True, text=True, timeout=5)
                    print(f"   - Electron 아키텍처: {file_result.stdout.strip()}")
                except Exception as e:
                    print(f"   - Electron 아키텍처 확인 실패: {e}")
            else:
                print(f"   - Electron 실행파일 존재: ❌ ({electron_path})")
        else:
            print(f"   - node_modules 존재: ❌ ({node_modules})")
            
        print("🔧 [OVERLAY_DEBUG] 초기화 완료\n")
        
    def start_overlay(self, port=17653):
        """Electron 오버레이 프로세스 시작"""
        print(f"🚀 [OVERLAY_DEBUG] 오버레이 시작 시도...")
        
        arch = platform.machine()
        print(f"   - 시스템 아키텍처: {arch}")
        
        # 1) _MEIPASS 내 번들 경로 1순위
        meipass_root = resource_path("overlay", "x64" if arch == "x86_64" else "arm64")
        app_exec = find_packaged_app(meipass_root)
        
        # 2) 실행파일 옆(_internal)에 수동 복사해 둔 경로 2순위
        if not app_exec:
            external_root = exe_dir_path("_internal", "overlay", "x64" if arch == "x86_64" else "arm64")
            print(f"   - 폴백 경로 시도: {external_root}")
            app_exec = find_packaged_app(external_root)
        
        print(f"   - 앱 실행파일 경로: {app_exec}")
        
        # 앱 실행파일 존재 확인
        if not app_exec or not os.path.exists(app_exec):
            print(f"❌ [OVERLAY_DEBUG] 패키지된 오버레이 앱을 찾을 수 없음: {app_exec}")
            
            # 프로덕션에서는 npm 폴백 금지
            if hasattr(sys, "_MEIPASS"):
                print("❌ [OVERLAY_DEBUG] 프로덕션 빌드 - npm 폴백 차단. .app을 exe 옆에 배치하거나 번들에 포함하세요.")
                return False
            else:
                print("   - 개발 모드(npm start)로 폴백...")
                return self._start_overlay_dev_mode()
        
        # 실행 권한/쿼런틴 정리(테스트 편의)
        try:
            subprocess.run(["chmod", "+x", app_exec], check=False)
            # 개발 테스트 중에만: 배포본은 서명/공증 권장
            subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(Path(app_exec).parents[2])], check=False)
        except Exception as _:
            pass
        
        try:
            # 환경 변수 설정
            env = os.environ.copy()
            env["OVERLAY_WS_PORT"] = str(port)
            print(f"   - WebSocket 포트: {port}")
            
            # .app 직접 실행
            print(f"   - subprocess.Popen 실행 중...")
            self.overlay_process = subprocess.Popen(
                [app_exec, f"--ws-port={port}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True
            )
            print(f"   - 프로세스 PID: {self.overlay_process.pid}")
            
            # 잠시 대기하여 즉시 종료되는지 확인
            time.sleep(2)
            poll_result = self.overlay_process.poll()
            
            if poll_result is None:
                print("✅ [OVERLAY_DEBUG] Electron 오버레이 시작 성공 (프로세스 실행 중)")
                return True
            else:
                print(f"❌ [OVERLAY_DEBUG] 프로세스가 즉시 종료됨 (exit code: {poll_result})")
                
                # stdout/stderr 출력
                try:
                    stdout, stderr = self.overlay_process.communicate(timeout=5)
                    if stdout:
                        print(f"   - STDOUT: {stdout}")
                    if stderr:
                        print(f"   - STDERR: {stderr}")
                except subprocess.TimeoutExpired:
                    print("   - 출력 읽기 시간 초과")
                
                return False
                
        except Exception as e:
            print(f"❌ [OVERLAY_DEBUG] 오버레이 시작 실패: {e}")
            print(f"   - 예외 타입: {type(e).__name__}")
            import traceback
            print(f"   - 스택 트레이스:\n{traceback.format_exc()}")
            return False
    
    def _start_with_system_electron(self, electron_cmd, port):
        """시스템 Electron으로 실행"""
        print(f"🔧 [OVERLAY_DEBUG] 시스템 Electron으로 실행...")
        print(f"   - 명령어: {electron_cmd} .")
        print(f"   - 작업 디렉토리: {self.current_dir}")
        
        try:
            # 환경 변수 설정
            env = os.environ.copy()
            env["OVERLAY_WS_PORT"] = str(port)
            print(f"   - WebSocket 포트: {port}")
            print(f"   - 환경 변수 개수: {len(env)}")
            
            # electron . 실행
            print(f"   - subprocess.Popen 실행 중...")
            self.overlay_process = subprocess.Popen(
                [electron_cmd, '.'],
                cwd=self.current_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True
            )
            print(f"   - 프로세스 PID: {self.overlay_process.pid}")
            
            # 잠시 대기하여 즉시 종료되는지 확인
            time.sleep(2)
            poll_result = self.overlay_process.poll()
            
            if poll_result is None:
                print("✅ [OVERLAY_DEBUG] Electron 오버레이 시작 성공 (시스템 Electron)")
                return True
            else:
                print(f"❌ [OVERLAY_DEBUG] 프로세스가 즉시 종료됨 (exit code: {poll_result})")
                
                # stdout/stderr 출력
                try:
                    stdout, stderr = self.overlay_process.communicate(timeout=5)
                    if stdout:
                        print(f"   - STDOUT: {stdout}")
                    if stderr:
                        print(f"   - STDERR: {stderr}")
                except subprocess.TimeoutExpired:
                    print("   - 출력 읽기 시간 초과")
                
                return False
                
        except Exception as e:
            print(f"❌ [OVERLAY_DEBUG] 시스템 Electron 시작 실패: {e}")
            print(f"   - 예외 타입: {type(e).__name__}")
            import traceback
            print(f"   - 스택 트레이스:\n{traceback.format_exc()}")
            return False
    
    def _start_overlay_dev_mode(self):
        """개발 환경에서 npm start로 실행"""
        print(f"🔧 [OVERLAY_DEBUG] 개발 모드로 실행...")
        print(f"   - 명령어: npm start")
        print(f"   - 작업 디렉토리: {self.current_dir}")
        
        try:
            # 환경 변수 설정
            env = os.environ.copy()
            print(f"   - 환경 변수 개수: {len(env)}")
            
            # npm start 실행
            print(f"   - subprocess.Popen 실행 중...")
            self.overlay_process = subprocess.Popen(
                ['npm', 'start'],
                cwd=self.current_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True
            )
            print(f"   - 프로세스 PID: {self.overlay_process.pid}")
            
            # 잠시 대기하여 즉시 종료되는지 확인
            time.sleep(2)
            poll_result = self.overlay_process.poll()
            
            if poll_result is None:
                print("✅ [OVERLAY_DEBUG] Electron 오버레이 시작 성공 (개발 모드)")
                return True
            else:
                print(f"❌ [OVERLAY_DEBUG] 프로세스가 즉시 종료됨 (exit code: {poll_result})")
                
                # stdout/stderr 출력
                try:
                    stdout, stderr = self.overlay_process.communicate(timeout=5)
                    if stdout:
                        print(f"   - STDOUT: {stdout}")
                    if stderr:
                        print(f"   - STDERR: {stderr}")
                except subprocess.TimeoutExpired:
                    print("   - 출력 읽기 시간 초과")
                
                return False
                
        except Exception as e:
            print(f"❌ [OVERLAY_DEBUG] 개발 모드 시작 실패: {e}")
            print(f"   - 예외 타입: {type(e).__name__}")
            import traceback
            print(f"   - 스택 트레이스:\n{traceback.format_exc()}")
            return False
    
    def stop_overlay(self):
        """Electron 오버레이 프로세스 중지"""
        print(f"🛑 [OVERLAY_DEBUG] 오버레이 중지 시작...")
        
        if self.overlay_process:
            try:
                print(f"   - 프로세스 PID: {self.overlay_process.pid}")
                print(f"   - terminate() 호출...")
                self.overlay_process.terminate()
                
                print(f"   - wait() 대기 중 (5초 timeout)...")
                self.overlay_process.wait(timeout=5)
                print("✅ [OVERLAY_DEBUG] Electron 오버레이 정상 중지됨")
                
            except subprocess.TimeoutExpired:
                print(f"   - 정상 종료 실패, kill() 호출...")
                self.overlay_process.kill()
                print("🔪 [OVERLAY_DEBUG] Electron 오버레이 강제 종료됨")
                
            except Exception as e:
                print(f"❌ [OVERLAY_DEBUG] 오버레이 종료 중 오류: {e}")
                print(f"   - 예외 타입: {type(e).__name__}")
        else:
            print(f"   - 중지할 프로세스 없음")
    
    def send_subtitle(self, original_text, translated_text):
        """오버레이에 자막 전송"""
        print(f"📤 [OVERLAY_DEBUG] 자막 전송 시작...")
        print(f"   - 원문: {original_text[:50]}{'...' if len(original_text) > 50 else ''}")
        print(f"   - 번역: {translated_text[:50]}{'...' if len(translated_text) > 50 else ''}")
        
        try:
            # 자막 데이터 생성
            subtitle_data = {
                'original': original_text,
                'translated': translated_text,
                'timestamp': time.time()
            }
            
            # 파일 경로
            subtitle_file = self.current_dir / 'subtitle_data.json'
            print(f"   - 저장 경로: {subtitle_file}")
            
            # 파일에 저장
            with open(subtitle_file, 'w', encoding='utf-8') as f:
                json.dump(subtitle_data, f, ensure_ascii=False, indent=2)
            
            print(f"   - 파일 크기: {subtitle_file.stat().st_size} bytes")
            print("✅ [OVERLAY_DEBUG] 자막 전송 성공")
            return True
            
        except Exception as e:
            print(f"❌ [OVERLAY_DEBUG] 자막 전송 실패: {e}")
            print(f"   - 예외 타입: {type(e).__name__}")
            import traceback
            print(f"   - 스택 트레이스:\n{traceback.format_exc()}")
            return False
    
    def send_subtitles_list(self, subtitles_list):
        """여러 자막을 배열로 전송"""
        print(f"📤 [OVERLAY_DEBUG] 자막 리스트 전송 시작... ({len(subtitles_list)}개)")
        
        try:
            # 자막 데이터 생성
            subtitle_data = {
                'subtitles': subtitles_list,
                'timestamp': time.time()
            }
            
            # 파일 경로
            subtitle_file = self.current_dir / 'subtitle_data.json'
            print(f"   - 저장 경로: {subtitle_file}")
            
            # 파일에 저장
            with open(subtitle_file, 'w', encoding='utf-8') as f:
                json.dump(subtitle_data, f, ensure_ascii=False, indent=2)
            
            print(f"   - 파일 크기: {subtitle_file.stat().st_size} bytes")
            print("✅ [OVERLAY_DEBUG] 자막 리스트 전송 성공")
            return True
            
        except Exception as e:
            print(f"❌ [OVERLAY_DEBUG] 자막 리스트 전송 실패: {e}")
            print(f"   - 예외 타입: {type(e).__name__}")
            import traceback
            print(f"   - 스택 트레이스:\n{traceback.format_exc()}")
            return False
    
    def update_subtitle(self, original_text, translated_text):
        """마지막 자막 업데이트"""
        return self.send_subtitle(original_text, translated_text)
    
    def clear_subtitles(self):
        """모든 자막 지우기"""
        print(f"🧹 [OVERLAY_DEBUG] 자막 지우기 시작...")
        
        try:
            subtitle_file = self.current_dir / 'subtitle_data.json'
            clear_data = {'action': 'clear', 'timestamp': time.time()}
            
            print(f"   - 저장 경로: {subtitle_file}")
            
            with open(subtitle_file, 'w', encoding='utf-8') as f:
                json.dump(clear_data, f, ensure_ascii=False, indent=2)
            
            print(f"   - 파일 크기: {subtitle_file.stat().st_size} bytes")
            print("✅ [OVERLAY_DEBUG] 자막 지우기 성공")
            return True
            
        except Exception as e:
            print(f"❌ [OVERLAY_DEBUG] 자막 지우기 실패: {e}")
            print(f"   - 예외 타입: {type(e).__name__}")
            return False

# 전역 브리지 인스턴스
overlay_bridge = OverlayBridge()

def start_overlay_bridge():
    """오버레이 브리지 시작"""
    return overlay_bridge.start_overlay()

def stop_overlay_bridge():
    """오버레이 브리지 중지"""
    overlay_bridge.stop_overlay()

def send_subtitle_to_overlay(original_text, translated_text):
    """오버레이에 자막 전송"""
    return overlay_bridge.send_subtitle(original_text, translated_text)

def update_overlay_subtitle(original_text, translated_text):
    """오버레이 자막 업데이트"""
    return overlay_bridge.update_subtitle(original_text, translated_text)

def clear_overlay_subtitles():
    """오버레이 자막 지우기"""
    return overlay_bridge.clear_subtitles()

if __name__ == "__main__":
    # 테스트용
    bridge = OverlayBridge()
    if bridge.start_overlay():
        try:
            time.sleep(3)
            bridge.send_subtitle("Hello world", "안녕하세요")
            time.sleep(3)
            bridge.send_subtitle("This is a test", "이것은 테스트입니다")
            
            input("Press Enter to stop...")
        finally:
            bridge.stop_overlay()