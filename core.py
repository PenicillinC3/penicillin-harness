import os #调用Windows，Mac或者其他的系统工具
import subprocess #执行命令行

try:    # 启用行编辑（方向键、历史），并修 macOS 下 UTF-8 退格问题
    import readline
    readline.parse_and_bind('set bind-tty-special-chars off')
    readline.parse_and_bind('set input-meta on')
    readline.parse_and_bind('set output-meta on')
    readline.parse_and_bind('set convert-meta off')
except ImportError:
    pass

from anthropic import Anthropic     #引用Anthropic兼容格式
from dotenv import load_dotenv  #引用这个为了解析.env文件

load_dotenv(override=True)    #强制加载并使用.env文件里面的url和模型

if os.getenv("ANTHROPIC_BASE_URL"):     #判断url有没有，并删除ANTHROPIC_AUTH_TOKEN，防止认证变量冲突
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL")) #定义api提供者，方便下文调用
MODEL = os.environ["MODEL_ID"]      #定义模型名

ENVIRONMENT_PROMPT = ( #环境提示词：windows系统用cmd，其它系统用bash
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix "
    "Bash or PowerShell syntax"
    if os.name == "nt" #获取系统类型
    else "Unix-like: the bash tool runs the system shell"
)
SYSTEM = ( #系统提示词，最初给模型的
    f"You are a coding agent at {os.getcwd()}. Environment: {ENVIRONMENT_PROMPT}. "
    "Use bash to solve tasks. Act, don't explain."
)

TOOLS = [{  #这个也是输入给模型的，告诉它有什么工具可以用
    "name": "bash",
    "description": "Run a shell command. Use for file operations, git, package management, etc.",
    #TOOL的描述并非装饰，对模型的能力有一定影响
    "input_schema": { #告诉模型工具的参数结构，生成内容块时，按照这个生成
        "type": "object" ,
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}]

#正式的工具调用，真的跑bash在这里
def run_bash(command: str) -> str: #其实就是run_bash(command)
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "!Dangerously! Permission denied."
    try:
        r = subprocess.run(command, shell=True, cwd=os.getcwd(),
                           capture_output=True, text=True, errors="replace", timeout=120)
        out = (r.stdout + r.stderr).strip()
        #此时更好的写法为：
        #if r.returncode != 0:
        #   err = (r.stderr or r.stdout).strip()
        #   return f"Error (exit: {r.returncode}): {err}"
        #out = r.stdout.strip()
        #下面的只是代表python运行错误，在bash里面可能运行错误但是回复正确
        return out[:50000] if out else "(No output)"
    except subprocess.TimeoutExpired:
        return "Timed out(120s)" #超时报错处理
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}" #系统或文件报错处理

#The Loop
def agent_loop(messages: list):
    while True:
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000
        )

        #本次的回复，可能是工具调用请求，在下面进行判断是否执行
        messages.append({"role": "assistant", "content": response.content})

        #在这里进行loop的核心判断
        tool_calls = [
            block for block in response.content if block.type == "tool_use"
        ]
        if not tool_calls:
            return

        #在这里调用工具，并拿到结果
        results = []
        for block in tool_calls:
            print(f"\033[33m$ {block.input['command']}\033[0m")
            output = run_bash(block.input['command'])
            print(output[:200])
            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": output}
            )

        #把结果放回去，继续循环
        messages.append({"role": "user", "content": results})

#程序入口
if __name__ == "__main__":
    print("Enter a question, press Enter to send.")

    history = [] #会话历史
    while True:
        try:
            query = input("> ")
        except(EOFError, KeyboardInterrupt):
            break
        #在这里把用户的第一句话注入
        history.append({"role": "user", "content": query})
        #开始循环
        agent_loop(history)
        #循环完成之后把输出信息输出
        response_content = history[-1]["content"]   #这里输出最后一次输出因为最后一次没有调用工具
        if isinstance(response_content, list):  #这里是因为模型的输出应为列表而不是字符串，防止打印出用户说的话
            for block in response_content:
                if getattr(block, "type", None) == "text":  #这里判断block的type类型，若为text就输出
                    print(block.text)
        print()     #换个行