from Convention.Runtime.GlobalConfig import *
from interface import OllamaAgent as Agent
import asyncio
import os

def set_cmd_title(title):
    if sys.platform == "win32":
        # 发送 ANSI 转义序列来修改 CMD 窗口标题
        sys.stdout.write(f"\033]0;{title}\007")
        sys.stdout.flush()

async def ainput(wait_seconds:float) -> Optional[str]:
    loop = asyncio.get_event_loop()
    
    def get_input():
        try:
            return input("\n>>")
        except EOFError:
            return ""

    input_task = loop.run_in_executor(None, get_input)
    while wait_seconds > 0:
        if input_task.done():
            return input_task.result()
        set_cmd_title("自动发言等待中: "+str(wait_seconds)+"s")
        wait_seconds -= 0.5
        await asyncio.sleep(0.5)
    return ""


async def main():
    agent = Agent(ProjectConfig())
    # 充当独立的作用域
    if True:
        if agent.config.FindItem("cls_in_start", False):
            os.system("cls")
        colors = [ConsoleFrontColor.RED, ConsoleFrontColor.GREEN, ConsoleFrontColor.YELLOW, ConsoleFrontColor.BLUE, ConsoleFrontColor.MAGENTA, ConsoleFrontColor.CYAN, ConsoleFrontColor.WHITE]
        symbols = PlatformIndicator.PrettyFace.split("\n")
        info_message = []
        if agent.vision_enable:
            info_message.append("多模态聊天已启动")
            info_message.append("提示：使用 @/path/to/image.png 来指定图片(目前仅支持一张)，否则将自动截图")
            info_message.append("支持的图片格式: .png, .jpg, .jpeg")
        else:
            info_message.append("文本聊天已启动")
        if agent.tts_enable:
            info_message.append("语音合成已启动")
        else:
            info_message.append("语音合成已禁用")
        info_message.append("输入 '/quit', '/exit', '/stop' 指令都可退出")
        info_message.append("当前模型: {model}".format(model=agent.model))
        for i in range(max(len(symbols),len(info_message))):
            first = symbols[i] if i < len(symbols) else ""
            second = info_message[i] if i < len(info_message) else ""
            print(ConsoleFrontColor.YELLOW, first, colors[i%len(colors)], second, ConsoleFrontColor.RESET)
        
    set_cmd_title("请开始对话")
    message = input(">>")
    AUTO_SPEAK_WAIT_SECOND = agent.config.FindItem("auto_speak_wait_second", 30.0)
    wait_second = AUTO_SPEAK_WAIT_SECOND
    set_cmd_title("AI发言中")
    while await agent.achat(message):
        message = await ainput(wait_second)
        if not message or message == "" or message == None:
            message = None
        else:
            wait_second = AUTO_SPEAK_WAIT_SECOND
        set_cmd_title("AI发言中")


if __name__ == "__main__":
    asyncio.run(main())