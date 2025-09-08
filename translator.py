#!/usr/bin/env python3
"""
Google Cloud Translate API를 사용한 간단한 번역 모듈
"""

import os
import html
from google.cloud import translate_v3 as translate
from google.oauth2 import service_account

class SimpleTranslator:
    def __init__(self, service_account_path=None):
        """
        번역기 초기화
        
        Args:
            service_account_path: 서비스 계정 키 파일 경로
        """
        try:
            if service_account_path and os.path.exists(service_account_path):
                self.creds = service_account.Credentials.from_service_account_file(service_account_path)
            else:
                # 환경 변수에서 인증 정보 사용
                self.creds = None
            
            self.translate_client = translate.TranslationServiceClient(credentials=self.creds)
            
            if self.creds and hasattr(self.creds, 'project_id'):
                self.project_id = self.creds.project_id
            else:
                self.project_id = os.environ.get('GOOGLE_CLOUD_PROJECT', 'your-project-id')
            
            self.location = "global"
            self.parent = f"projects/{self.project_id}/locations/{self.location}"
            
            print(f"[TRANSLATOR] 초기화 완료 - Project: {self.project_id}")
            
        except Exception as e:
            print(f"[TRANSLATOR] 초기화 실패: {e}")
            self.translate_client = None
            self.parent = None
    
    def translate_text(self, text, source_lang="ko", target_lang="en"):
        """
        텍스트 번역
        
        Args:
            text: 번역할 텍스트
            source_lang: 소스 언어 코드 (예: "ko")
            target_lang: 대상 언어 코드 (예: "en")
            
        Returns:
            번역된 텍스트 또는 원본 텍스트 (번역 실패 시)
        """
        if not self.translate_client or not text.strip():
            return text
        
        try:
            request = {
                "parent": self.parent,
                "contents": [text],
                "mime_type": "text/plain",
                "source_language_code": source_lang,
                "target_language_code": target_lang,
            }
            
            response = self.translate_client.translate_text(request=request)
            translated_text = response.translations[0].translated_text
            
            # HTML 엔티티 디코딩
            return html.unescape(translated_text)
            
        except Exception as e:
            print(f"[TRANSLATOR] 번역 실패 ({source_lang} -> {target_lang}): {e}")
            return text  # 번역 실패 시 원본 텍스트 반환
    
    def translate_ko_to_en(self, korean_text):
        """한국어 -> 영어 번역"""
        return self.translate_text(korean_text, "ko", "en")
    
    def is_available(self):
        """번역 서비스 사용 가능 여부"""
        return self.translate_client is not None

# 전역 번역기 인스턴스
_translator = None

def get_translator():
    """전역 번역기 인스턴스 가져오기"""
    global _translator
    if _translator is None:
        # 서비스 키 파일 경로 자동 감지
        service_key_path = os.path.join(os.path.dirname(__file__), "service-account-key.json")
        _translator = SimpleTranslator(service_key_path)
    return _translator

def translate_korean_to_english(text):
    """간편 함수: 한국어 -> 영어"""
    translator = get_translator()
    return translator.translate_ko_to_en(text)

if __name__ == "__main__":
    # 테스트 코드
    translator = get_translator()
    
    if translator.is_available():
        test_text = "안녕하세요. 오늘 날씨가 좋네요."
        result = translator.translate_ko_to_en(test_text)
        print(f"원문: {test_text}")
        print(f"번역: {result}")
    else:
        print("번역 서비스를 사용할 수 없습니다.")