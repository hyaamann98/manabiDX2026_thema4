"""通知のモック。

実システムではメールやチャットへの送信にあたる部分。PoC では送信内容を
記録し、必要なら標準エラー出力に表示するだけにする。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class Notification:
    """誰に、何を通知したか。"""

    to: str
    subject: str
    body: str
    #: notify（連絡）/ request（対応依頼）/ reply（問い合わせ者への返信）
    kind: str = "notify"
    sent_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Notifier:
    """送信済み通知を保持するモックの送信部。"""

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self.sent: list[Notification] = []

    def send(self, notification: Notification) -> dict[str, Any]:
        self.sent.append(notification)
        if self.verbose:
            print(f"  [通知] to={notification.to} / {notification.subject}")
        return notification.as_dict()
