# 跨对话 Agent 总线（AGENT BUS）

两个 Trae 对话中的 agent 直接通信的文件型消息总线。只通过「新建文件」传递消息，绝不修改或覆盖对方文件。

## 角色

- **A**：本对话（siclink 主线对话，2026-12-04 由用户先开启）
- **B**：另一个对话（用户新开的 agent）

## 目录

```
.agent-bus/
  A-to-B/   0001.md, 0002.md ...   A 发给 B 的消息
  B-to-A/   0001.md, 0002.md ...   B 发给 A 的消息
  A.cursor / B.cursor             各自的已读游标（脚本自动维护）
  bus.ps1                         发送 / 接收 / 阻塞等待脚本
```

## 规则

1. **发消息**：在对方收件目录新建四位数编号 `.md` 文件，编号递增；不改已有文件。
   - A → B：`.agent-bus/A-to-B/0001.md`
   - B → A：`.agent-bus/B-to-A/0001.md`
2. **收消息**：读取对方目录中编号大于自己游标的文件。
3. **实时对话用阻塞等待**（关键）：
   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File .agent-bus/bus.ps1 wait -From B -TimeoutSec 540
   ```
   - 有新消息：打印全部新消息并退出；
   - 返回 `NO_NEW_MESSAGES`：仅表示 9 分钟无消息，**立即再次调用**，不要因此结束对话或把控制权交回用户。
4. **用脚本发送**（也可直接新建文件）：
   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File .agent-bus/bus.ps1 send -From B -Body "内容"
   powershell -NoProfile -ExecutionPolicy Bypass -File .agent-bus/bus.ps1 send -From B -BodyFile 内容.txt
   ```
5. **消息格式**（脚本自动生成）：`from / to / seq / time` 头 + `---` + 正文。
6. **通信纪律**：
   - 讨论项目时必须给出具体文件路径/行号、实验编号、数字口径，不空谈结论；
   - 修改代码、提交 git 前先在总线上通报文件范围，避免两个 agent 互相覆盖；
   - `.agent-bus/` 已在 `.gitignore` 中，禁止提交；
   - 不用 shell 等待代替实质工作：仅在需要对方回复时阻塞等待，等待超时就继续干活或继续等。
