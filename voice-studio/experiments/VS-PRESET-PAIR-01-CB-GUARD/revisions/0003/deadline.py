"""One decision owner, absolute monotonic expiry and latched abort. Adapted from guard r2."""
import os,time

LIMIT=30_000_000_000
class Gate:
    def __init__(self,c,clock=time.monotonic_ns):
        self.c,self.clock=c,clock
        self.abort=self.deadline=None
        self.dispatched=False
    def dispatch(self,launch):
        if self.abort or self.deadline is not None or self.dispatched:return False
        self.dispatched=True
        launch()
        return True
    def fail(self,why):
        if not self.abort:self.abort=why
        return self.abort
    def event(self,reading=None,*,expired=False,monitor_lost=False,signal=lambda x:None):
        if self.abort:return self.abort
        if monitor_lost:return self.fail('monitor_loss')
        if reading is not None:
            try:
                v=self.c.checked_temperatures(lambda:reading)
                action,_,_=self.c.evaluate(v)
            except Exception:return self.fail('telemetry_loss')
            if action=='kill':return self.fail('critical')
        elif not expired:return self.fail('telemetry_loss')
        now=self.clock()
        if expired or (self.deadline is not None and now>=self.deadline):
            return self.fail('deadline')
        if self.deadline is None and v['junction']>=98:
            self.deadline=now+LIMIT
            signal('stop')
            return 'pause'
        if self.deadline is not None and v['junction']<=85:
            # Sample time alone is insufficient. Re-read at the point of decision.
            if self.clock()>=self.deadline:return self.fail('deadline')
            signal('continue')
            self.deadline=None
            return 'resume'
        return 'hold'

def arm_timer(fd,absolute_ns):
    os.timerfd_settime_ns(fd,flags=os.TFD_TIMER_ABSTIME,initial=absolute_ns)

def reading(j=86,**kw):
    return dict({'edge':58,'junction':j,'mem':62},**kw)

