"""Resource-scoped dependencies between exclusive H2D and D2H streams.

Leases cover reads as well as writes. Logical ownership changes never permit a
Host allocation or device slot to be overwritten before its last DMA completes.
"""


class ExclusiveTransferFence:
    def __init__(self, stream, event, dependencies=(), keepalive=None):
        self.stream = stream
        self.event = event
        self.completed = False
        self.dependencies = tuple(dependencies)
        self.keepalive = keepalive
        # Assigned by the optimized submitter under the pool lock.
        self.sequence = None

    @staticmethod
    def synchronize_fifos(fences):
        """Join the latest required event per FIFO, keeping resource edges.

        Sequenced fences must come from the same submitter. Demand-list order
        need not match submission order. A tail also covers scale refreshes.
        Never complete earlier fences if their tail synchronization fails.
        """
        groups = {}
        for fence in dict.fromkeys(fences):
            if fence.completed:
                continue
            if fence.sequence is None:
                fence.synchronize()
            else:
                groups.setdefault(fence.stream, []).append(fence)
        for group in groups.values():
            max(group, key=lambda fence: fence.sequence).synchronize()
            for fence in group:
                fence.complete()

    def wait_on(self, stream):
        if not self.completed and stream != self.stream:
            stream.wait_event(self.event)

    def query(self):
        if not self.completed and self.event.query():
            self.complete()
        return self.completed

    def synchronize(self):
        if not self.completed:
            self.event.synchronize()
            self.complete()

    def complete(self):
        # Completion also proves every predecessor finished. Keep event and
        # tensor references alive until then; use iteration for long DMA chains.
        pending = [self]
        while pending:
            fence = pending.pop()
            if fence.completed:
                continue
            fence.completed = True
            pending.extend(fence.dependencies)
            fence.dependencies = ()
            fence.keepalive = None


class ExclusiveTransferQueue:
    def __init__(self, submit):
        self.submit = submit
        self.leases = {}

    def enqueue(self, direction, resources, operation):
        resources = tuple(resources)
        dependencies = tuple(
            dict.fromkeys(
                self.leases[key] for key in resources if key in self.leases and not self.leases[key].completed
            )
        )
        fence = self.submit(direction, dependencies, operation)
        for key in resources:
            self.leases[key] = fence
        return fence

    def ready(self, resources):
        """Nonblocking test used before queuing speculative work."""
        return all(self.leases[key].query() for key in resources if key in self.leases)

    def retire_completed(self):
        completed = {fence for fence in set(self.leases.values()) if fence.query()}
        self.leases = {key: fence for key, fence in self.leases.items() if fence not in completed}

    def complete(self):
        """Only after the owner has drained ALL streams used by this queue."""
        for fence in set(self.leases.values()):
            fence.complete()
        self.leases.clear()
