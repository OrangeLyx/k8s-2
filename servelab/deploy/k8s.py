"""serving namespace 里的 K8s 操作：提交、删除、查 Pod / 日志 / 事件。"""
from __future__ import annotations

from kubernetes.client.rest import ApiException

from servelab import kube
from servelab.config import SERVING_NS as NAMESPACE


class Kube:
    def __init__(self):
        self.core, self.apps = kube.core(), kube.apps()

    def ensure_namespace(self) -> None:
        kube.ensure_namespace(NAMESPACE)

    def get_deployment(self, name: str):
        try:
            return self.apps.read_namespaced_deployment(name, NAMESPACE)
        except ApiException as e:
            if e.status == 404:
                return None
            raise

    def apply(self, deployment: dict, service: dict) -> None:
        # 先建 Service（不占资源，名字不合法之类的错误能先暴露），再建 Deployment
        name = deployment["metadata"]["name"]
        try:
            self.core.create_namespaced_service(NAMESPACE, service)
        except ApiException as e:
            if e.status != 409:
                raise
        if self.get_deployment(name):
            self.apps.replace_namespaced_deployment(name, NAMESPACE, deployment)
        else:
            self.apps.create_namespaced_deployment(NAMESPACE, deployment)

    def delete(self, name: str) -> None:
        for fn in (self.apps.delete_namespaced_deployment, self.core.delete_namespaced_service):
            try:
                fn(name, NAMESPACE)
            except ApiException as e:
                if e.status != 404:
                    raise

    def pods(self, name: str):
        return [p for p in self.core.list_namespaced_pod(NAMESPACE, label_selector=f"app={name}").items
                if not p.metadata.deletion_timestamp]

    def previous_log_tail(self, pod: str) -> str:
        """上一个容器（崩溃的那个）的最后一行日志，相当于 kubectl logs --previous。"""
        try:
            out = self.core.read_namespaced_pod_log(pod, NAMESPACE, previous=True, tail_lines=1)
            return out.strip()
        except ApiException:
            return ""

    def last_event(self, pod: str, contains: str = "") -> str:
        evs = self.core.list_namespaced_event(NAMESPACE, field_selector=f"involvedObject.name={pod}").items
        evs = [e for e in evs if contains in (e.message or "")]
        evs.sort(key=lambda e: e.last_timestamp or e.event_time or e.metadata.creation_timestamp)
        return f"{evs[-1].reason}: {evs[-1].message}" if evs else ""
