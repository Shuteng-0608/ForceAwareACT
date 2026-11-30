"""Query scheduling on the action clock, with no catch-up bursts or time warp."""
from .contracts import timestamp


class QuerySchedule:
    def __init__(self, origin_ns, config):
        self.origin_ns = timestamp(origin_ns)
        self.period_ns = config.query_period_ns
        self.next_ns = self.origin_ns
        self.current_ns = None
        self.cycles = self.missed_slots = 0

    def begin(self, now_ns):
        now_ns = timestamp(now_ns)
        if self.current_ns is not None or now_ns < self.next_ns:
            raise ValueError("query is active or its scheduled time has not arrived")
        anchor = self.origin_ns + (now_ns-self.origin_ns)//self.period_ns*self.period_ns
        if self.cycles:
            self.missed_slots += (anchor-self.next_ns)//self.period_ns
        self.current_ns = anchor
        self.cycles += 1
        return anchor

    def finish(self, now_ns):
        now_ns = timestamp(now_ns)
        if self.current_ns is None or now_ns < self.current_ns:
            raise ValueError("query must begin before it finishes")
        self.next_ns = self.origin_ns + ((now_ns-self.origin_ns)//self.period_ns+1)*self.period_ns
        self.missed_slots += max(0, (self.next_ns-self.current_ns)//self.period_ns-1)
        self.current_ns = None
        return self.next_ns

    def report(self):
        return dict(period_ms=self.period_ns/1e6, cycles=self.cycles,
                    missed_query_slots=self.missed_slots)
