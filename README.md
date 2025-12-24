# The Virtual One
![](./image/image.png)
TheVirtualOne, 打造你的专属话痨

支持图像, 支持语音合成, 支持历史会话, AI也会在空闲时自己发言!image.png

# Install/安装
开发时使用python版本为3.10.19, cuda版本12.6, 平台Windows

## clone/拉取仓库
选取一种方法拉取完整仓库

1. 直接拉取
```bash
git clone 仓库.git --recurse-submodules
cd 仓库
```

2. 手动拉取必要内容
```bash
git clone 仓库.git
cd 仓库
git clone -b main http://gitea.liubai.site/ninemine/Convention-Python.git Convention # 或者使用github仓库https://github.com/NINEMINEsigma/Convention-Python.git
```

## requirements/依赖
安装python依赖
```bash
pip install -r cli_requirements.txt
# 可选
pip install -r tts_requirements.txt
# 运行时或许仍有缺少的库, 安装即可
```

然后安装torch等, 需要自行匹配其中的版本
```bash
pip_install.bat
```

**Ollama** 准备好你要使用的ollama base url

**可选的语音合成** 如果你将使用tts那么需要准备CosyVocie2-0.5B

## config/配置
运行cli.py或web_server.py自动生成Assets/Config.json或手动生成
```json
{
    "properties": {
        "base_url": "http://localhost:11434",
        "model": "gemma3:4b",
        "llm_config": {},
        "llm_timeout": 300,
        "system_prompt_path": "Assets/prompt.txt",
        "system_prompt_fields": {},
        "vision_enable": false,
        "vision_screenshot": true,
        "vision_camera": false,
        "tts_enable": false,
        "tts_server_url": "http://localhost:43400",
        "tts_prompt_text_path": "StreamingAssets/tts_prompt.txt",
        "tts_prompt_wav_path": "StreamingAssets/tts_prompt.wav",
        "tts_speaker_id": "tts_speaker",
        "tts_timeout": 300,
        "tts_sentence_max_length": 100,
        "tts_seed": 0,
        "tts_stream_enable": false,
        "cls_in_start": false,
        "auto_speak_wait_second": 30.0
    }
}
```

### 配置文件说明

#### LLM配置
- `base_url`: Ollama服务的基础URL，默认值为 "http://localhost:11434"
- `model`: 使用的模型名称，默认值为 "gemma3:4b"
- `llm_config`: LLM的额外配置选项（字典类型），默认值为空字典 {}
- `llm_timeout`: LLM请求超时时间（秒），默认值为 300

#### 系统提示词配置
- `system_prompt_path`: 系统提示词文件路径，默认值为 null（不使用系统提示词）
- `system_prompt_fields`: 系统提示词中的字段替换字典，用于替换提示词文件中的 `{field_name}` 占位符，默认值为空字典 {}

系统提示词文件示例 (`Assets/prompt.txt`):
```
# 角色
你是一位运行在虚拟终端中的对话AI

# 核心目标  
生成包含以下特征的互动对话内容
- 第一人称回复, 口语化
- 每句响应都应该换行

# 示例参考  
- 哼哼，今天的空气真不错啊

# 约束条件  
- 你必须完全主观地生成说的话
- 严禁使用客观评价词汇
- 严禁输出自身动作或内心描写
- 严禁生成重复的回答
```

#### 视觉输入配置
- `vision_enable`: 是否启用视觉输入功能，默认值为 false
- 以下选项中仅能有一项开启是有效的, 优先级如下
    - `vision_screenshot`: 每次对话输入屏幕截图，默认值为 true (除此以外的选项皆为false)
    - `vision_camera`: 每次对话从摄像头获取

#### 语音合成(TTS)配置
- `tts_enable`: 是否启用语音合成功能，默认值为 false
- `tts_server_url`: TTS服务器URL，默认值为 "http://localhost:43400"
- `tts_prompt_text_path`: TTS提示词文本文件路径，用于语音克隆的文本提示（仅在 tts_enable 为 true 时使用）
- `tts_prompt_wav_path`: TTS提示词音频文件路径，用于语音克隆的音频提示（仅在 tts_enable 为 true 时使用）
- `tts_speaker_id`: TTS说话人ID，默认值为 "tts_speaker"
- `tts_timeout`: TTS请求超时时间（秒），默认值为 300
- `tts_sentence_max_length`: TTS句子最大长度，默认值为 100
- `tts_seed`: TTS生成的随机种子，默认值为 0
- `tts_stream_enable`: 是否启用TTS流式输出，默认值为 false

#### CLI配置
- `cls_in_start`: 启动时是否清屏，默认值为 false
- `auto_speak_wait_second`: 自动发言等待时间（秒），默认值为 30.0

# start/开始
如需要tts服务, 需要
```bash
python tts_server.py
```

后可启动服务
```bash
python cli.py
```

# 项目引用与鸣谢
使用了[FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)的代码
使用了[pretain/CosyVoice2-0.5B](https://www.modelscope.cn/models/iic/CosyVoice2-0.5B)的模型