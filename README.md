

> **License / 许可:** Original code authored by bennix: **MITNC-1.0**.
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
Original code authored by bennix is licensed under MITNC-1.0 - see the [LICENSE](LICENSE) file for details.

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
[MITNC-1.0](LICENSE) · [Scope / 许可范围](LICENSING.md)

## Official distribution territory and assumption of risk

**Worldwide distribution excluding the European Economic Area (EEA).** The maintainer offers this non-commercial community release outside the EEA. The maintainer distributes this release free of charge, does not display advertisements in it, and does not collect or monetize users’ personal data in connection with its distribution. The EEA comprises the Member States of the European Union, Iceland, Liechtenstein and Norway. The maintainer does not offer official installers, system images, pre-built binaries, binary updates or support to persons located in the EEA. If you are located in the EEA, please do not download these materials from the maintainer’s official distribution channels.

**Source code and future releases.** The license accompanying each version governs that version. For any future version expressly released under separate terms excluding the EEA, persons located in the EEA must not download, clone or compile the covered source code to the extent provided by those terms and permitted by applicable law. This notice preserves rights already granted, including rights under applicable open-source and third-party licenses.

**Disclaimer and user responsibility.** To the fullest extent permitted by applicable law, the software and associated materials are provided “as is,” without warranty of any kind. Users assume the risks of their own acquisition, compilation, installation and use, and are responsible for complying with laws applicable to their conduct. Back up important data, isolate experimental workflows and verify automated output. To the fullest extent permitted by law, the maintainer disclaims liability for loss of data, damage to systems or other loss arising from such use. Mandatory statutory rights and liability that cannot lawfully be excluded remain unaffected.
