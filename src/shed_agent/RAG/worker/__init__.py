"""学术文献入库后台 Worker 调度子包。

本子包提供按队列隔离的固定协程池（``RagWorker`` / ``WorkerOptions``）以及基于 PostgreSQL
``LISTEN/NOTIFY`` 的低延迟唤醒、Schema 校验与只读队列健康巡检能力（``check_schema`` /
``read_status``）；所有业务消息的领取、租约与终态结算均仍由各业务消费服务负责。
"""

from .pool import DEFAULT_CONCURRENCY, RagWorker, WorkerOptions
from .postgres import check_schema, read_status

__all__ = ["DEFAULT_CONCURRENCY", "RagWorker", "WorkerOptions", "check_schema", "read_status"]
