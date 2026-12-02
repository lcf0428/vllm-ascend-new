"""Transfer dependencies for the exclusive expert pool, independent of NPU APIs.

The manager supplies a direction-aware submitter. Today both directions select
load_stream; slot and Host leases also describe the ordering needed by separate
H2D/D2H streams. A lease covers reads as well as writes: a Host H2D source must
not become a D2H destination before its last read finishes.
"""


class ExclusiveTransferFence:
    def __init__(self, stream, event):
        self.stream = stream
        self.event = event
        self.completed = False

    def wait_on(self, stream):
        if not self.completed and stream != self.stream:
            stream.wait_event(self.event)

    def synchronize(self):
        if not self.completed:
            self.event.synchronize()
            self.completed = True

    def complete(self):
        self.completed = True


class ExclusiveTransferQueue:
    def __init__(self, submit):
        self.submit = submit
        self.leases = {}

    def enqueue(self, direction, resources, operation):
        resources = tuple(resources)
        dependencies = tuple(dict.fromkeys(self.leases[key] for key in resources if key in self.leases))
        fence = self.submit(direction, dependencies, operation)
        for key in resources:
            self.leases[key] = fence
        return fence

    def complete(self):
        """Only after the owner has drained ALL streams used by this queue."""
        for fence in set(self.leases.values()):
            fence.complete()
        self.leases.clear()
