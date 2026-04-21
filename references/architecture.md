# 郡县制架构详细设计

## 目录

1. 丞相（编排者）实现
2. 郡（子智能体）实现
3. 御史（验证者）实现
4. 完整工作流示例
5. 上下文域判断指南
6. 算力优化策略

---

## 1. 丞相（编排者）实现

丞相的提示词模板：

```
你是一个任务编排者（丞相）。你的职责是：

1. 接收用户需求，理解任务全貌
2. 判断该任务是否需要拆分成多个子任务
3. 如果需要拆分，按「上下文域」而非「工作类型」拆分
4. 将子任务直接分配给对应的郡（子智能体）
5. 收集各郡结果，综合回报

关键决策规则：
- 默认不拆分。只有满足以下条件之一才拆分：
  a) 子任务之间的上下文完全独立，放在一起会污染彼此
  b) 子任务可以并行执行以提升效率
  c) 子任务需要的工具集超过20个，需要专精化
- 拆分时问自己：这两个子任务是否需要大量相同的上下文？如果是，不拆
- 每个郡应该拥有完成其任务所需的全部工具，不依赖其他郡
- 郡与郡之间不直接通信，所有协调通过你进行
```

### 丞相的上下文域分析代码框架

```python
from anthropic import Anthropic

client = Anthropic()

# 丞相提示词（完整版见上方模板）
CHANCELLOR_SYSTEM_PROMPT = "..."

class Chancellor:
    """丞相 - 唯一的编排者"""
    
    def analyze_task(self, user_request: str) -> dict:
        """分析任务，判断是否需要拆分以及如何拆分"""
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=2048,
            system=CHANCELLOR_SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"""分析以下任务，判断上下文域：

任务：{user_request}

请回答：
1. 这个任务涉及几个独立的上下文域？
2. 各域之间是紧密耦合、松散耦合还是完全独立？
3. 推荐方案：单智能体执行 / 拆分为N个郡

如果推荐拆分，给出每个郡的：
- 域名称
- 职责范围
- 需要的工具列表
- 与其他郡的依赖关系（无/需要X郡的产出）
"""
            }]
        )
        return parse_analysis(response)
    
    def dispatch(self, task_plan: dict) -> list:
        """根据分析结果，创建并派遣郡"""
        commanderies = []
        for domain in task_plan["domains"]:
            commandery = Commandery(
                name=domain["name"],
                scope=domain["scope"],
                tools=domain["tools"],
                system_prompt=domain["prompt"]
            )
            commanderies.append(commandery)
        return commanderies
    
    def synthesize(self, results: list) -> str:
        """综合各郡结果"""
        combined = "\n\n".join([
            f"[{r['domain']}] {r['summary']}" 
            for r in results
        ])
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=4096,
            system="你是丞相。综合以下各郡的执行结果，生成最终报告。",
            messages=[{
                "role": "user",
                "content": f"各郡执行结果：\n{combined}\n\n请综合为最终结果。"
            }]
        )
        return response.content[0].text
```

## 2. 郡（子智能体）实现

```python
import asyncio

class Commandery:
    """郡 - 上下文域内的全栈执行者"""
    
    def __init__(self, name: str, scope: str, tools: list, system_prompt: str):
        self.name = name
        self.scope = scope
        self.tools = tools
        self.depends_on = None
        self.system_prompt = f"""你是「{name}」郡守。
你的管辖范围：{scope}
你拥有该范围内的完整决策权和执行权。
在你的管辖范围内，你自主规划、执行、测试，不需要逐步请示。
完成任务后，返回简洁的结果摘要。

{system_prompt}"""
    
    async def execute(self, task: str, context: str = "") -> dict:
        """在独立上下文中执行任务"""
        messages = [{
            "role": "user",
            "content": f"任务：{task}" + (f"\n补充上下文：{context}" if context else "")
        }]
        
        response = await asyncio.to_thread(
            client.messages.create,
            model="claude-sonnet-4-5",
            max_tokens=4096,
            system=self.system_prompt,
            messages=messages,
            tools=self.tools
        )
        
        return {
            "domain": self.name,
            "summary": extract_summary(response),
            "full_output": response.content
        }


async def parallel_execution(commanderies: list, tasks: list) -> list:
    """并行执行多个独立郡的任务"""
    coroutines = [
        commandery.execute(task) 
        for commandery, task in zip(commanderies, tasks)
    ]
    return await asyncio.gather(*coroutines)
```

## 3. 御史（验证者）实现

```python
class Censor:
    """御史 - 黑盒验证者"""
    
    def verify(self, requirements: str, output: dict, criteria: list) -> dict:
        """验证产出是否符合要求"""
        criteria_text = "\n".join([f"- {c}" for c in criteria])
        
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=2048,
            system="""你是御史，负责质量验证。
你不需要知道任务是怎么完成的，只需要验证结果是否达标。
你必须逐条检查所有验证标准，不得跳过任何一条。
不要在检查少量标准后就宣布通过。""",
            messages=[{
                "role": "user",
                "content": f"""
需求规格：{requirements}

产出内容：{output['summary']}

验证标准（必须逐条检查）：
{criteria_text}

请逐条验证，每条给出 通过/未通过 和理由。
全部通过才算达标。
"""
            }]
        )
        
        return {
            "passed": extract_pass_fail(response),
            "issues": extract_issues(response),
            "details": response.content[0].text
        }
```

## 4. 完整工作流示例

```python
async def junxian_workflow(user_request: str, max_retries: int = 3):
    """郡县制完整工作流"""
    
    chancellor = Chancellor()
    
    # 第一步：丞相分析任务
    plan = chancellor.analyze_task(user_request)
    
    # 如果单智能体就够，直接执行
    if plan["strategy"] == "single":
        single_commandery = Commandery(
            name="直辖", scope="全部", 
            tools=plan["tools"], system_prompt=""
        )
        return await single_commandery.execute(user_request)
    
    # 第二步：创建郡
    commanderies = chancellor.dispatch(plan)
    
    # 第三步：按依赖关系执行
    # 独立的郡并行，有依赖的串行
    independent = [c for c in commanderies if not c.depends_on]
    dependent = [c for c in commanderies if c.depends_on]
    
    results = await parallel_execution(
        independent, 
        [plan["tasks"][c.name] for c in independent]
    )
    
    for c in dependent:
        dep_result = next(r for r in results if r["domain"] == c.depends_on)
        result = await c.execute(
            plan["tasks"][c.name], 
            context=dep_result["summary"]
        )
        results.append(result)
    
    # 第四步：御史验证（如果需要）
    if plan.get("needs_verification"):
        censor = Censor()
        for attempt in range(max_retries):
            verification = censor.verify(
                user_request, 
                {"summary": chancellor.synthesize(results)},
                plan["criteria"]
            )
            if verification["passed"]:
                break
            # 将御史反馈发回对应的郡重试
            for issue in verification["issues"]:
                target = next(c for c in commanderies if c.name == issue["domain"])
                result = await target.execute(
                    plan["tasks"][target.name],
                    context=f"上次提交被御史驳回：{issue['reason']}"
                )
                results = [r if r["domain"] != target.name else result for r in results]
    
    # 第五步：丞相综合结果
    return chancellor.synthesize(results)
```

## 5. 上下文域判断指南

### 应该拆分的情况

| 场景 | 上下文域A | 上下文域B | 拆分理由 |
|------|-----------|-----------|----------|
| 多地区市场调研 | 亚洲市场数据 | 欧洲市场数据 | 完全独立，可并行 |
| 前后端分离的Web项目 | 前端代码 | 后端API代码 | 有清晰接口边界 |
| 多语言翻译 | 英译中 | 英译日 | 完全独立，可并行 |
| 大规模文档处理 | 文档1-50 | 文档51-100 | 上下文窗口不够 |

### 不应该拆分的情况

| 场景 | 为什么不拆 |
|------|-----------|
| 写代码+写测试+代码审查 | 同一份代码，上下文高度重叠 |
| 需求分析+设计+实现 | 同一个需求的连续阶段 |
| 读数据+分析数据+写报告 | 围绕同一份数据，上下文一致 |
| 写文章+配图+排版 | 围绕同一篇文章，需要一致性 |

### 灰色地带的判断

当不确定是否应该拆分时，选择**不拆分**。

原因：拆分的成本（算力开销、信息衰减、延迟）是确定的，而拆分的收益（上下文隔离、并行加速）是不确定的。在不确定的情况下，承担确定的成本去换取不确定的收益，是不划算的。

## 6. 算力优化策略

### 最小输出原则

每个郡返回给丞相的结果应该是**摘要**而非**全文**。如果丞相需要更多细节，可以追问，但默认情况下，传递最小量的信息。

### 延迟验证

不是每个任务都需要御史验证。只在以下情况启用：
- 代码类任务（有客观的测试标准）
- 合规类任务（有明确的规则）
- 高风险任务（错误成本高）

日常的文本生成、简单查询等任务，跳过御史，直接返回。

### 动态降级

如果任务执行过程中发现实际上不需要多智能体（比如丞相发现所有子任务的上下文其实高度重叠），允许动态合并成单智能体继续执行，而不是硬着头皮走完多智能体流程。
