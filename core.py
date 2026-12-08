import os #调用Windows，Mac或者其他的系统工具
import subprocess #执行命令行
from pathlib import Path #创建工具时用这个path更顺手，下面还有一层作用
import re   #正则表达式，用来在下面约束模型
import json #todolist
import ast  #todolist
import uuid #上下文压缩新增
import glob #上下文压缩新增

import yaml #skills system

from sympy import false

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
SKILLS_DIR = WORKDIR / "skills"
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL")) #定义api提供者，方便下文调用
MODEL = os.environ["MODEL_ID"]      #定义模型名

ENVIRONMENT_PROMPT = ( #环境提示词：windows系统用cmd，其它系统用bash
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix "
    "Bash or PowerShell syntax"
    if os.name == "nt" #获取系统类型
    else "Unix-like: the bash tool runs the system shell"
)

class SkillLoader:
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self.skills: dict[str, dict[str, str]] = {}
        self.scan()

    #把整个.md拆成两个部分，头部为dict，正文为str
    @staticmethod
    def parse_frontmatter(text: str) -> tuple[dict, str]:
        lines = text.splitlines(keepends=True)
        if not lines or lines[0].rstrip("\r\n") != "---":
            return {}, text
        closing_index = next(
            (index for index, line in enumerate(lines[1:], start=1)
             if line.rstrip("\r\n") == "---"),
            None,
        )
        if closing_index is None:
            return {}, text
        
        frontmatter = "".join(lines[1:closing_index])
        body = "".join(lines[closing_index+1:]).strip()
        try:
            metadata = yaml.safe_load(frontmatter) or {}
        except yaml.YAMLError:
            metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}
        return metadata, body
    
    #把名字和描述扫出来，放进目录里
    def scan(self):
        self.skills.clear()
        if not self.skills_dir.exists():
            return
        
        skills_root = self.skills_dir.resolve()
        for manifest in sorted(self.skills_dir.glob("*/SKILL.md")):
            if (not manifest.is_file() 
                    or not manifest.resolve().is_relative_to(skills_root)):
                continue
            content = manifest.read_text(encoding="utf-8")#读文件
            metadata, body = self.parse_frontmatter(content)#把头和身体分开
            raw_name = metadata.get("name")
            name = raw_name.strip() if isinstance(raw_name, str) else ""
            name = name or manifest.parent.name
            raw_description = metadata.get("description")
            description = raw_description.strip() if isinstance(raw_description, str) else ""
            description = description or body.split("\n", 1)[0]
            description = " ".join(str(description).lstrip("# ").split())#删除所有的“#”和空格
            self.skills[name] = {
                "name": name,
                "description": description,
                "content": content,
            }
            
    def catalog(self) -> str:
        if not self.skills:
            return "(No skills found)"
        return "\n".join(
            f"- {skill['name']}: {skill['description']}" 
            for skill in self.skills.values()
        )
    
    def load(self, name: str) -> str:
        skill = self.skills.get(name)
        if skill:
            return skill["content"]
        available = ", ".join(self.skills) or "none"
        return f"Error: Unknown skill '{name}'. Available: {available}"

#加载skills
SKILL_LOADER = SkillLoader(SKILLS_DIR)

def build_system_prompt() -> str:
    return (
        f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
        "Use tools to solve tasks. "
        "Act, don't explain.\n\n"
        "Before starting any multi-step task, use todo_write to plan your steps. "
        "Update status as you go."
        f"Skills available:\n{SKILL_LOADER.catalog()}\n\n"
        "Use load_skill to read the full instructions when a skill applies."
    )

#系统提示词，最初给模型的
SYSTEM = build_system_prompt()
SUB_SYSTEM = (  #给子代理的
    f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
    "Complete the given task, then return a concise final answer."
)

#正式的工具调用，真的跑bash在这里
def run_bash(command: str) -> str:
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

#在工作区中查找文件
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

class TodoManager:  #任务管理器：负责管理任务，更新任务状态，向用户显示等
    def __init__(self):
        self.items: list[dict] = []
    
    def update(self, todos: list | str) -> str:    #更新检查任务状态
        if isinstance(todos, str):
            try:
                todos = json.loads(todos)
            except json.JSONDecodeError:
                try:
                    todos = ast.literal_eval(todos)
                except (SyntaxError, ValueError) as e:
                    raise ValueError("Todos must be a list or JSON array string.") from e
        if not isinstance(todos, list):
            raise ValueError("Todos must be a list.")
        if len(todos) > 20:
            raise ValueError("Max 20 todos allowed.")
        
        validated = []  #已完成的任务
        in_progress_count = 0
        for index, todo in enumerate(todos):
            if not isinstance(todo, dict):
                raise ValueError(f"Todos[{index}] must be an object.")
            
            content = str(todo.get("content", "")).strip()
            status = str(todo.get("status", "pending")).lower()
            if not content:
                raise ValueError(f"Todos[{index}] must have a content.")
            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"Todos[{index}] has an invalid status '{status}'.")
            if status == "in_progress":
                in_progress_count += 1
            validated.append({"content": content, "status": status})
            
        #（单agent）一次一个任务
        if in_progress_count > 1:
            raise ValueError("Only one todo can be in progress at a time.")
        
        self.items = validated
        return self.render()
    
    #标识和统计
    def render(self) -> str:
        if not self.items:
            return "No todos."
        
        lines = []
        for todo in self.items:
            marker = {
                "pending": "[ ]",
                "in_progress": "[~]",
                "completed": "[v]",
            }[todo["status"]]
            lines.append(f"{marker} {todo['content']}")
        
        done = sum(todo["status"] == "completed" for todo in self.items)
        lines.append(f"\n({done}/{len(self.items)} completed)")
        return "\n".join(lines)
    
TODO = TodoManager()

#新工具：写todolist
def run_todo_write(todos: list | str) -> str:
        try:
            output = TODO.update(todos)
        except ValueError as e:
            return f"Error: {e}"
        print(f"\n\033[33m## Current Tasks\033[0m\n{output}")
        return output

#TOOLS和TOOLS_HANDLERS要放在下面，python是由上到下执行的
#现在是base tools了，因为subagent不需要task和skills
BASE_TOOLS = [#这个也是输入给模型的，告诉它有什么工具可以用
    {"name": "bash","description": "Run a shell command. Use for file operations, git, package management, etc.",
    #TOOL的描述并非装饰，对模型的能力有一定影响
    "input_schema": { #告诉模型工具的参数结构，生成内容块时，按照这个生成
    "type": "object" ,"properties": {"command": {"type": "string"}},"required": ["command"],},},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to a file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in a file once.",
    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_content": {"type": "string"}, "new_content": {"type": "string"}}, "required": ["path", "old_content", "new_content"]}},
    {"name": "glob", "description": "Find files matching a glob pattern; ** matches recursively.",
     "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}},
    {"name": "todo_write", "description": "Create and manage a task list for your current coding session.",
     "input_schema": {"type": "object", "properties": {"todos": {"type": "array", "maxItems": 20, "items": {"type": "object", "properties": {"content": {"type": "string", "minLength": 1}, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}}, "required": ["content", "status"]}}}, "required": ["todos"]}},
]
COMPACT_TOOL = {    #在这里定义压缩上下文工具
    "name": "compact",
    "description": "Summarize earlier conversation to free context space.",
    "input_schema": {"type": "object", "properties": {}},
}
SKILL_TOOL = [
{"name": "load_skill", "description": "Load the full SKILL.md content by skill name.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
]

#工具分发
BASE_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob, "todo_write": run_todo_write,
}

#Hooks系统，相当于对纯净loop的插件
HOOKS = {"UserPromptSubmit": [],#提示词注入
         "PreToolUse": [],      #在使用工具之前的
         "PostToolUse": [],     #使用工具后的
         "Stop": []             #没有调用工具之后，回答之前
         }

def register_hook(event: str, callback):
    HOOKS[event].append(callback)

#触发hook和hook上面的工具
def trigger_hook(event: str, *args):
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:
            return result
    return None

#Permission判断 （现已注册为hook放在loop前）

DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if=", "> /dev/sda"]
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&\()])"
    #r"" 让python不转义
    #(?i) 忽略大小写
    #(?:在这里开始匹配行首：^或者中括号里面的内容[;&|()\n])
    #\s*匹配一个或多个空白字符
    #(?:rm|del)在这里匹配这两个命令
    #最后先行断言
)
DESTRUCTIVE = ["rm ", "> /etc/", "chmod 777"]

def check_deny_list(command: str) -> str | None:
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list."
    return None

def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))  #在命令中匹配

def permission_hook(block): #就是之前权限的pass逻辑
    #这个工具应该在调用工具之前上钩子
    if block.name == "bash":
        command = block.input.get("command", "")
        #直接禁止的部分
        for pattern in DENY_LIST:
            if pattern in command:
                print(f"\n\033[33mBlocked: '{pattern}' is on the deny list. \033[0m")
                return "Permission denied."
        #用户审批阶段（潜在危险）
        if contains_destructive_command(command) or any(
            kw in command for kw in DESTRUCTIVE
        ):
            print(f"\n\033[33mPotentially destructive command. \033[0m")
            print(f"    Tool: {block.name}({block.input})")
            choice = input("Do you want to continue? [y/N]: ").strip().lower().lower()
            if choice not in ["y", "yes"]:
                return "Permission denied by user."
    #用户审批（越界）
    if block.name in ("read_file", "write_file", "edit_file"):
        path = block.input.get("path", "")
        if not (WORKDIR / path).resolve().is_relative_to(WORKDIR):
            print(f"\n\033[33m[permission] Access outside working directory. \033[0m")
            print(f"    Tool: {block.name}({block.input})")
            choice = input("Do you want to continue? [y/N]: ").strip().lower()
            if choice not in ["y", "yes"]:
                return "Permission denied by user."
    return None
    
#使用工具前的hooks

#打印每一次工具调用
def log_hook(block):
    args_preview = str(list(block.input.values())[:2])[:60]
    print(f"\033[90m[TOOLS] {block.name}({args_preview})\033[0m")
    return None

#使用工具后的hooks

#告知用户回复太大了
def large_output_hook(block, output):
    if len(str(output)) > 100000:
        print(f"\033[33m[HOOK] Large output from {block.name}: {len(str(output))} chars\033[0m")
    return None

#loop结束后的hooks

#打印有多少次工具调用
def summary_hook(messages: list):
    tool_count = sum(1 for m in messages
                     for b in (m.get("content") if isinstance(m.get("content"), list) else [])
                     if isinstance(b, dict) and b.get("type") == "tool_result")
    print(f"\033[90m[SUM] Stop: session used {tool_count} tool calls\033[0m")
    return None

#注册hooks
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("PostToolUse", large_output_hook)
register_hook("Stop", summary_hook)

#现在执行工具变为函数，使loop更加简洁
def execute_tool(block, handlers: dict) -> str:
    blocked = trigger_hook("PreToolUse", block)
    if blocked:
        return str(blocked)
    handler = handlers.get(block.name)
    try:
        output = handler(**block.input) if handler else f"Unknown: {block.name}"
    except Exception as e:
        output = f"Error: {e}"
        
    trigger_hook("PostToolUse", block, output)
    return str(output)

#上下文压缩
class ContextCompactor:
    CONTEXT_CHAR_LIMIT = 50000              #上下文压缩阈值
    TOOL_RESULT_BATCH_CHAR_LIMIT = 200000   #单批工具结果压缩阈值
    LARGE_RESULT_CHAR_LIMIT = 30000         #单次工具结果压缩阈值
    SUMMARY_INPUT_CHAR_LIMIT = 80000        #给调用摘要模型的prompt以及上下文
    KEEP_RECENT_RESULTS = 10                #保留最近n个工具结果
    KEEP_RECENT_MESSAGES = 10               #保留最近n个消息
    
    def __init__(self, llm_client, model: str, transcript_dir: Path, tool_results_dir: Path):
        self.client = llm_client
        self.model = model
        self.transcript_dir = transcript_dir
        self.tool_results_dir = tool_results_dir
    
    @staticmethod
    def estimate_chars(messages: list) -> int:#把暂存文件的字节数算出来
        return len(json.dumps(messages, default=str, ensure_ascii=False))
    
    @staticmethod
    def block_type(block):
        return block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
    
    @staticmethod
    def has_tool_use(cls, message: dict) -> bool:
        content = message.get("content")
        return (
            message.get("role") == "assistant"
            and isinstance(content, dict) 
            and any(cls.block_type(block) == "tool_use" for block in content)
        )
    
    @staticmethod
    def is_tool_result(message: dict) -> bool:
        content = message.get("content")
        return (
            message.get("role") == "user"
            and isinstance(content, list) 
            and any(isinstance(block, dict) and block.get("type") == "tool_result" for block in content)
        )
    
    @staticmethod
    def unseen_tool_result_positions(messages: list) -> set[tuple[int, int]]:
        last_assistant = next(
            (index for index in range(len(messages) - 1, -1, -1)
             if messages[index].get("role") == "assistant")
        )

#subagent：

#先设定好subagent的工具，也就是没有TodoList和task
SUB_TOOLS = list(BASE_TOOLS)
SUB_HANDLERS = dict(BASE_HANDLERS)

#这里写一个小工具，把subagent的回复内容以str返回来
def extract_text(content) -> str:
    if not isinstance(content, list):
        return str(content)
    return "\n".join(
        getattr(block, "text", "")
        for block in content
        if getattr(block, "type", None) == "text"
    )

def run_subagent(prompt: str) -> str:
    print(f"\033[35m[Subagent summoned]\033[0m")
    messages = [{"role": "user", "content": prompt}]
    
    for _ in range(30):
        response = client.messages.create(
            model=MODEL,
            system=SYSTEM,
            messages=messages,
            tools=TOOLS,
            max_tokens=8000
        )
        messages.append({"role": "assistant", "content": response.content})
        tool_calls = [
            block for block in response.content if block.type == "tool_use"
        ]
        if not tool_calls:
            force = trigger_hook("Stop", messages)
            if force:
                messages.append({"role": "user", "content": force})
                continue
            print(f"\033[33m[Subagent done]\033[0m")
            return extract_text(response.content) or "(No summary)"

        results = []
        used_todo = False
        for block in tool_calls:
            output = execute_tool(block, SUB_HANDLERS)
            print(f"  \033[90m[sub] {block.name}: {output[:100]}\033[0m")
            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": output}
            )
        messages.append({"role": "user", "content": results})
    
    print("\033[35m[Subagent stopped]\033[0m")
    return "Subagent stopped after 30 turns without a final answer."

#分配Task
TASK_TOOL = {
    "name": "task",
    "description": "Run a subagent with fresh conversation context and return its final text. You need to simply write the skills that subagent will use in prompt.",
    "input_schema": {
        "type": "object",
        "properties": {"prompt": {"type": "string", "minLength": 1}},
        "required": ["prompt"],
    },
}

#现在的总工具集
TOOLS = [*BASE_TOOLS, TASK_TOOL, SKILL_TOOL, COMPACT_TOOL]
TOOL_HANDLERS = {**BASE_HANDLERS, 
                 "task": run_subagent,
                 "load_skill": SKILL_LOADER.load,
                 }

#The Loop (CORE)
def agent_loop(messages: list):
    rounds_since_todo = 0
    while True:
        response = client.messages.create(
            model=MODEL, 
            system=SYSTEM, 
            messages=messages,
            tools=TOOLS, 
            max_tokens=8000
        )

        #本次的回复，可能是工具调用请求，在下面进行判断是否执行
        messages.append({"role": "assistant", "content": response.content})

        #在这里进行loop的核心判断
        tool_calls = [
            block for block in response.content if block.type == "tool_use"
        ]
        if not tool_calls:
            force = trigger_hook("Stop", messages)
            if force:
                messages.append({"role": "user", "content": force})
                continue
            return

        #在这里调用工具，并拿到结果
        results = []
        used_todo = False
        for block in tool_calls:
            output = execute_tool(block, TOOL_HANDLERS)
            if block.name == "todo_write":
                used_todo = True
            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": output}
            )
        rounds_since_todo = 0 if used_todo else rounds_since_todo + 1
        if rounds_since_todo == 3:
            results.append({"type": "text", "text": "<reminder>Update your todos.</reminder>"})
            rounds_since_todo = 0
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
        if query.strip().lower() in ("exit", "quit"):
            break
        #在这里把用户的第一句话注入
        trigger_hook("UserPromptSubmit", query)
        history.append({"role": "user", "content": query})
        #开始循环
        agent_loop(history)
        #循环完成之后把输出信息输出
        for block in history[-1]["content"]:
            if getattr(block, "type", None) == "text":  #这里判断block的type类型，若为text就输出
                print(block.text)
        print()     #换个行
