

> **License / 许可:** Original code authored by bennix: **GPL-3.0-only**.
> Upstream and third-party material retain their original terms and notices.
> See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md) for the current licensing scope.


---

# AI Voice Assistant

## English

### Introduction
This project is an AI Voice Assistant that allows users to record their voice and receive transcriptions and responses using AI models. The application is built with Python, leveraging PyQt5 for the GUI, PyAudio for audio recording, Whisper for transcription, and Ollama for generating responses. Response time depends on your machine.

### Features
- **Audio Recording**: Start and stop voice recordings.
- **Device Selection**: Choose input devices for recording.
- **Transcription**: Convert recorded audio to text using Whisper.
- **AI Responses**: Generate responses based on the transcribed text using Ollama.

### Requirements
- Python 3.x
- PyQt5
- PyAudio
- Whisper
- Ollama

### Installation
1. Clone the repository:
    ```bash
    git clone https://github.com/yourusername/ai-voice-assistant.git
    cd ai-voice-assistant
    ```

2. Install the required packages:
    ```bash
    pip install PyQt5 pyaudio whisper ollama
    ```

### Usage
1. Run the application:
    ```bash
    python assiant.py
    ```

2. Select an input device from the dropdown menu.

3. Click the "Start AI Talking" button to begin recording.

4. After stopping the recording, the transcribed text and AI-generated responses will be displayed in the application.


### License
Original code authored by bennix is licensed under GPL-3.0-only - see the [LICENSE](LICENSE) file for details.

---

## 中文

### 介绍
这个项目是一个AI语音助手，允许用户录制他们的语音并使用AI模型接收转录和响应。该应用程序使用Python构建，利用PyQt5进行GUI，使用PyAudio进行音频录制，使用Whisper进行转录，使用Ollama生成响应。响应时间根据您的机器的性能，会略有不同。

### 功能
- **音频录制**：开始和停止语音录制。
- **设备选择**：选择录音输入设备。
- **转录**：使用Whisper将录制的音频转换为文本。
- **AI响应**：基于转录文本使用Ollama生成响应。

### 要求
- Python 3.x
- PyQt5
- PyAudio
- Whisper
- Ollama

### 安装
1. 克隆仓库：
    ```bash
    git clone https://github.com/yourusername/ai-voice-assistant.git
    cd ai-voice-assistant
    ```

2. 安装所需软件包：
    ```bash
    pip install PyQt5 pyaudio whisper ollama
    ```

### 使用方法
1. 运行应用程序：
    ```bash
    python assiant.py
    ```

2. 从下拉菜单中选择一个输入设备。

3. 点击“Start AI Talking”按钮开始录音。

4. 停止录音后，转录文本和AI生成的响应将显示在应用程序中。



### 许可证
此项目是根据MIT许可证授权的

## Notice for users in the European Union (EU)

The maintainer offers this community release free of charge for education, research and personal experimentation. This describes the maintainer’s non-commercial distribution. Your rights to use, modify and redistribute the software are governed by the applicable licenses.

Back up important files before running experimental workflows. Use copies of your data and review any permissions you grant. Where a feature runs commands, automates a browser or modifies a system, test it in an isolated environment first. Verify AI-generated output before acting on it. If you enable an external service, review which files, prompts or other data it receives.

The software and any pre-built binaries are provided “as is” to the extent permitted by applicable law. Your mandatory rights under EU law remain unaffected.
