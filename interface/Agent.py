from Convention.Runtime.GlobalConfig import *
from typing import *
from abc import ABC, abstractmethod
import wave
import io
import numpy as np
import pyaudio
import re
import os

_pyaudio_instance: pyaudio.PyAudio | None = None
_pyaudio_stream: pyaudio.Stream | None = None
_current_sample_rate: int | None = None


def _parse_wav_chunk(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """
    解析WAV数据，返回音频数组和采样率
    """
    wav_file = wave.open(io.BytesIO(wav_bytes))
    sample_rate = wav_file.getframerate()
    n_channels = wav_file.getnchannels()
    sample_width = wav_file.getsampwidth()
    n_frames = wav_file.getnframes()
    audio_bytes = wav_file.readframes(n_frames)
    wav_file.close()

    if sample_width == 2:
        audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
    elif sample_width == 4:
        audio_data_32 = np.frombuffer(audio_bytes, dtype=np.int32)
        max_val = np.abs(audio_data_32).max()
        if max_val > 0:
            audio_data = (audio_data_32 / max_val * 32767).astype(np.int16)
        else:
            audio_data = np.zeros(len(audio_data_32), dtype=np.int16)
    else:
        raise ValueError(f"Unsupported sample width: {sample_width}")

    if n_channels == 2:
        audio_data = audio_data.reshape(-1, 2).mean(axis=1).astype(np.int16)

    audio_data = np.clip(audio_data, -32768, 32767).astype(np.int16)
    return audio_data, sample_rate


def _play_audio_chunk(audio_data: np.ndarray, sample_rate: int) -> None:
    """
    使用PyAudio播放音频数组
    """
    global _pyaudio_instance, _pyaudio_stream, _current_sample_rate

    if _pyaudio_instance is None or _current_sample_rate != sample_rate:
        if _pyaudio_stream is not None:
            try:
                _pyaudio_stream.stop_stream()
                _pyaudio_stream.close()
            except Exception:
                pass
        if _pyaudio_instance is not None:
            try:
                _pyaudio_instance.terminate()
            except Exception:
                pass

        frames_per_buffer = max(int(sample_rate * 0.02), 256)
        _pyaudio_instance = pyaudio.PyAudio()
        _pyaudio_stream = _pyaudio_instance.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=sample_rate,
            output=True,
            frames_per_buffer=frames_per_buffer
        )
        _current_sample_rate = sample_rate

    if audio_data.dtype != np.int16:
        max_val = np.abs(audio_data).max()
        if max_val > 0:
            audio_data = (audio_data / max_val * 32767).astype(np.int16)
        else:
            audio_data = np.zeros_like(audio_data, dtype=np.int16)

    chunk_size = 4096
    audio_bytes = audio_data.tobytes()
    for i in range(0, len(audio_bytes), chunk_size):
        chunk = audio_bytes[i:i + chunk_size]
        if _pyaudio_stream is not None:
            _pyaudio_stream.write(chunk)


def _play_audio_sync(audio_data: bytes) -> None:
    if not audio_data:
        return
    audio_array, sample_rate = _parse_wav_chunk(audio_data)
    _play_audio_chunk(audio_array, sample_rate)


def _extract_image_paths(text: str) -> list[str]:
    """
    从文本中提取所有以 @ 开头的图片路径
    
    Args:
        text: 用户输入的文本
        
    Returns:
        图片路径列表
    """
    # 匹配 @ 开头的路径，支持引号包裹的路径
    pattern = r'@["\']?([^"\'\s]+\.(?:png|jpg|jpeg))["\']?'
    matches = re.findall(pattern, text, re.IGNORECASE)
    valid_paths = []
    for match in matches:
        if os.path.isfile(match) and match.lower().endswith(('.png', '.jpg', '.jpeg')):
            valid_paths.append(match)
    return valid_paths


def _remove_image_paths_from_text(text: str, image_paths: list[str]) -> str:
    """
    从文本中移除图片路径引用
    
    Args:
        text: 原始文本
        image_paths: 图片路径列表
        
    Returns:
        清理后的文本
    """
    result = text
    for path in image_paths:
        # 移除 @path 格式的引用
        result = re.sub(rf'@["\']?{re.escape(path)}["\']?', '[图片]', result, flags=re.IGNORECASE)
    # 清理多余的空格
    result = re.sub(r'\s+', ' ', result).strip()
    return result


def _image_file_to_base64(image_path: str) -> str:
    """
    将图片文件转换为 base64 编码
    
    Args:
        image_path: 图片文件路径
        
    Returns:
        base64 编码的字符串
    """
    try:
        import base64
        with open(image_path, 'rb') as image_file:
            image_data = image_file.read()
            return base64.b64encode(image_data).decode('utf-8')
    except Exception as e:
        return None


def _capture_screenshot() -> str:
    """
    截取当前屏幕并转换为 base64 编码
    
    Returns:
        base64 编码的截图字符串
    """
    try:
        # 使用 PIL ImageGrab 截取屏幕
        from PIL import ImageGrab
        from io import BytesIO
        import base64
        screenshot = ImageGrab.grab()
        buffered = BytesIO()
        screenshot.save(buffered, format="PNG")
        image_data = buffered.getvalue()
        return base64.b64encode(image_data).decode('utf-8')
    except Exception as e:
        return None


def capture_camera() -> str:
    """
    捕获摄像头并转换为 base64 编码
    
    Returns:
        base64 编码的摄像头字符串
    """
    import cv2
    import numpy as np
    import base64
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        return None
    ret, frame = camera.read()
    camera.release()
    return base64.b64encode(frame).decode('utf-8')


class Agent(ABC):
    def __init__(self, config: GlobalConfig):
        self.config = config
        # llm连接
        self.base_url:      str = self.config.FindItem("base_url", "http://localhost:11434")
        self.model:         str = self.config.FindItem("model", "gemma3:4b")
        self.llm_config:    dict = self.config.FindItem("llm_config", {})
        self.llm_timeout:   int = self.config.FindItem("llm_timeout", 300)
        self.conversation_history: list = []
        self.chat_path:     str = "/api/chat"
        self.end_symbol:    list = ['。', '？', '！']
        # llm提示词
        system_prompt_path:     str = self.config.FindItem("system_prompt_path", None)
        system_prompt_fields:   dict = self.config.FindItem("system_prompt_fields", {})
        self.system_prompt:     Optional[str] = ToolFile(system_prompt_path).LoadAsText() if system_prompt_path is not None else None
        if self.system_prompt is not None:
            for field, value in system_prompt_fields.items():
                self.system_prompt = self.system_prompt.replace(f"{{{field}}}", value)
        # 视觉输入设置
        self.vision_enable: bool = self.config.FindItem("vision_enable", False)
        if self.vision_enable:
            # 是否允许截图
            self.vision_screenshot: bool = self.config.FindItem("vision_screenshot", True)
            # 是否允许使用摄像头
            self.vision_camera:     bool = self.config.FindItem("vision_camera", False)
        else:
            self.vision_screenshot: bool = False
            self.vision_camera:     bool = False
        # 语音合成设置
        self.tts_enable: bool = self.config.FindItem("tts_enable", False)
        if self.tts_enable:
            import asyncio
            self.tts_server_url:            str = self.config.FindItem("tts_server_url", "http://localhost:43400")
            self.tts_prompt_text:           str = ToolFile(self.config.FindItem("tts_prompt_text_path", None)).LoadAsText()
            self.tts_prompt_wav_path:       str = self.config.FindItem("tts_prompt_wav_path", None)
            self.tts_speaker_id:            str = self.config.FindItem("tts_speaker_id", "tts_speaker")
            self.tts_timeout:               int = self.config.FindItem("tts_timeout", 300)
            self.tts_sentence_max_length:   int = self.config.FindItem("tts_sentence_max_length", 100)
            self.tts_seed:                  int = self.config.FindItem("tts_seed", 0)
            self.tts_stream_enable:         bool = self.config.FindItem("tts_stream_enable", False)
            self.audio_play_queue:          asyncio.Queue = asyncio.Queue()
        self.config.SaveProperties()

    def _make_system_message(self, message: str) -> dict:
        return {
            "role": "system",
            "content": message
        }

    def _make_user_message(self, message: Optional[str] = None, image_base64_list: Optional[list[str]] = None) -> dict:
        return {
            "role": "user",
            "content": message,
            "images": image_base64_list
        }
    
    def _make_assistant_message(self, message: str) -> dict:
        return {
            "role": "assistant",
            "content": message
        }

    @abstractmethod
    async def _achat(self, message: Optional[str] = None, image_base64_list: Optional[list[str]] = None) -> str:...

    async def play_audio_thread_action(self) -> None:
        import asyncio
        while True:
            audio_data = await self.audio_play_queue.get()
            if audio_data is None:
                self.audio_play_queue.task_done()
                break
            await asyncio.to_thread(_play_audio_sync, audio_data)

    def _parse_message(self, message: Optional[str] = None) -> tuple[bool, Optional[str], Optional[list[str]]]:
        if message in ["/stop", "/exit", "/quit"]:
            return True, None, None
        if message in ["/clear"]:
            self.conversation_history.clear()
            if self.system_prompt is not None:
                self.conversation_history.append(self._make_system_message(self.system_prompt))
            return False, None, None
        if message in ["", None]:
            if self.vision_enable:
                if self.vision_screenshot:
                    image_base64 = _capture_screenshot()
                elif self.vision_camera:
                    image_base64 = capture_camera()
                else:
                    return False, None, None
                return False, None, [image_base64]
            else:
                return False, None, None
        
        image_paths = _extract_image_paths(message)
        if image_paths is not None and len(image_paths) > 0:
            image_base64_list = []
            for image_path in image_paths:
                image_base64 = _image_file_to_base64(image_path)
                if image_base64:
                    image_base64_list.append(image_base64)
            message = _remove_image_paths_from_text(message, image_paths)
            return False, message, image_base64_list
        elif self.vision_enable:
            if self.vision_screenshot:
                image_base64 = _capture_screenshot()
            elif self.vision_camera:
                image_base64 = capture_camera()
            else:
                return False, message, None
            return False, message, [image_base64]
        return False, message, None

    async def achat(self, message: Optional[str] = None) -> bool:
        if self.conversation_history is None or len(self.conversation_history) == 0:
            if self.system_prompt is not None:
                self.conversation_history.append(self._make_system_message(self.system_prompt))
        if self.tts_enable:
            self.audio_play_thread:         threading.Thread = threading.Thread(target=self.play_audio_thread_action)
            self.audio_play_thread.start()
        message_item = self._parse_message(message)
        is_stop = message_item[0]
        if is_stop:
            return False
        message, image_base64_list = message_item[1], message_item[2]
        response = await self._achat(message, image_base64_list)
        self.conversation_history.append(self._make_assistant_message(response))
        if self.tts_enable:
            await self.audio_play_queue.put(None)
            self.audio_play_thread.join()
        return True

    async def play_vocal(self, text: str) -> None:
        import requests
        if self.tts_enable == False:
            return
        if len(text) == 0 or not text:
            return
        tts_server_url = f"{self.tts_server_url}/api/synthesis/sft"
        header = {
            "accept": "application/json"
        }
        data = {
            'text': text,
            'speaker_id': self.tts_speaker_id,
            'stream': self.tts_stream_enable,
        }
        response = requests.post(tts_server_url, data=data, stream=True, timeout=self.tts_timeout, headers=header)
        if response.status_code != 200:
            raise Exception(f"语音合成失败: {response.status_code} - {response.text}")
        await self.audio_play_queue.put(response.content)


class OllamaAgent(Agent):

    def __init__(self, config: GlobalConfig):
        super().__init__(config)

    async def _achat(self, message: Optional[str] = None, image_base64_list: Optional[list[str]] = None) -> str:
        import aiohttp
        import json
        import asyncio
        url = f"{self.base_url}{self.chat_path}"
        if message is not None and image_base64_list is not None:
            self.conversation_history.append(self._make_user_message(message, image_base64_list))
        payload = {
            "model": self.model,
            "messages": self.conversation_history,
            "stream": True,
            "options": self.llm_config
        }
        buffer_response = ""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        raise Exception(f"Ollama API 错误: {response.status} - {error_text}")
                    
                    # Ollama 流式响应是按行返回的 JSON
                    async for line_bytes in response.content:
                        if not line_bytes:
                            continue

                        try:
                            line_text = line_bytes.decode('utf-8').strip()
                            if not line_text:
                                continue

                            data = json.loads(line_text)
                            print(ConsoleFrontColor.LIGHTGREEN_EX, end="")
                            if 'message' in data and 'content' in data['message']:
                                chunk = data['message']['content']
                                if chunk:
                                    await asyncio.sleep(0.01)
                                    print(chunk, end='', flush=True)
                                    for ch in chunk:
                                        buffer_response += ch
                                        if len(buffer_response) > 20:
                                            if ch in self.end_symbol:
                                                if self.tts_enable:
                                                    await self.play_vocal(buffer_response.strip())
                                                buffer_response = ""
                            # 检查是否完成
                            if data.get('done', False):
                                print(ConsoleFrontColor.RESET, end="")
                                break
                        except json.JSONDecodeError:
                            continue
                        except Exception as e:
                            raise Exception(f"解析响应错误: {e}")
                
            buffer_response = buffer_response.strip()
            if len(buffer_response) > 0:
                if self.tts_enable:
                    await self.play_vocal(buffer_response)

            return buffer_response
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise

        
        