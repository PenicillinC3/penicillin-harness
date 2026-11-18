import os #调用Windows，Mac或者其他的系统工具
import subprocess #执行命令行
from pathlib import Path #创建工具时用这个path更顺手，下面还有一层作用
import re   #正则表达式，用来在下面约束模型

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

WORKDIR = Path.cwd()    #规范化路径，方便下面使模型不跑出工作区外
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL")) #定义api提供者，方便下文调用
MODEL = os.environ["MODEL_ID"]      #定义模型名

ENVIRONMENT_PROMPT = ( #环境提示词：windows系统用cmd，其它系统用bash
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix "
    "Bash or PowerShell syntax"
    if os.name == "nt" #获取系统类型
    else "Unix-like: the bash tool runs the system shell"
)
SYSTEM = ( #系统提示词，最初给模型的
    f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
    "Use bash to solve tasks. Act, don't explain."
)



#正式的工具调用，真的跑bash在这里
def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "!Dangerously! Permission denied."
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, errors="replace", timeout=120)
        if r.returncode != 0:
           err = (r.stderr or r.stdout).strip()
           return f"Error (exit: {r.returncode}): {err}"
        out = r.stdout.strip()
        #下面的只是代表python运行错误，在bash里面可能运行错误但是回复正确
        return out[:50000] if out else "(No output)"
    except subprocess.TimeoutExpired:
        return "Timed out(120s)" #超时报错处理
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}" #系统或文件报错处理

#新增几个工具，给几个手

#前置，规范化路径&不越界
def safe_path(p: str) -> Path:    #确保模型的动作不会超出工作区
    path = (WORKDIR / p).resolve()      #规范化绝对路径，得到真实路径
    if not path.is_relative_to(WORKDIR): 
        raise ValueError(f"{p} is not a relative path")
    return path

#读文件
def run_read(path: str, limit: int | None = None) -> str: #传进来路径和限制行数
    try:
        lines = safe_path(path).read_text(encoding="utf-8").splitlines() #在这里读文本
        #.splitlines()使多行文本以list格式存储，便于模型阅读
        if limit and limit < len(lines):    #防止撑爆上下文
            lines = lines[:limit] + [f"...({len(lines) - limit} more lines)"]
        return "\n".join(lines) #拼接为字符串
    except Exception as e:
        return f"Error: {e}"

#创建文件
def run_write(path: str, content: str) -> str:
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True) #写文件之前先创建父目录，若已存在就pass
        file_path.write_text(content, encoding="utf-8")   #在这里创建文件
        return f"Wrote {len(content)} chars to {path}"  #返回工具调用结果
    except Exception as e:
        return f"Error: {e}"

#编辑文件
def run_edit(path: str, old_content: str, new_content: str) -> str:
    try:
        file_path = safe_path(path)
        text = file_path.read_text(encoding="utf-8")
        if old_content not in text:
            return f"Error: {old_content} not in {path}"
        file_path.write_text(text.replace(old_content, new_content, 1), encoding="utf-8")
        #.write_text()是把文件的字符全量替换
        #上面的.replace()中的1是代表只替换第一个找到的字符而不是替换所有找到的
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"

#run_glob()用来在工作区中查找文件
def run_glob(pattern: str) -> str:
    import glob as g
    try:
        matches = sorted({
            match for match in g.glob(pattern, root_dir=WORKDIR, recursive=True)
            #从根目录开始查找并sort，pattern可以让模型传来的通配符生效
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR)
        })
        shown = matches[:200] #把匹配结果写进shown里面
        if len(matches) > 200:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown) if shown else "(No matches)"
    except Exception as e:
        return f"Error: {e}"

#TOOLS和TOOLS_HANDLERS要放在下面，python是由上到下执行的
TOOLS = [#这个也是输入给模型的，告诉它有什么工具可以用
    {"name": "bash","description": "Run a shell command. Use for file operations, git, package management, etc.",
    #TOOL的描述并非装饰，对模型的能力有一定影响
    "input_schema": { #告诉模型工具的参数结构，生成内容块时，按照这个生成
    "type": "object" ,"properties": {"command": {"type": "string"}},"required": ["command"],},},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to a file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in a file once.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
    {"name": "glob", "description": "Find files matching a glob pattern; ** matches recursively.",
     "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}},
]

#工具分发
TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write, "edit_file": run_edit, "glob": run_glob,
}

#Permission判断

#第一层，永远禁止的：
DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if=", "> /dev/sda"]

def check_deny_list(command: str) -> str | None:
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list."
    return None

#第二层，需要用户审批的：
DESTRUCTIVE_COMMAND_WORD = re.compile(r"")

#The Loop (CORE)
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
            print(f"\033[33m$ {block.name}\033[0m")
            #原来只有一个bash，现在要获取工具名再调用
            handler = TOOL_HANDLERS.get(block.name)
            output = handler(**block.input)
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
        try:    #输入框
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
