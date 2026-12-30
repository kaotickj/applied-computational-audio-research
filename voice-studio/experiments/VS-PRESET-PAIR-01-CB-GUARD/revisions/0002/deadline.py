"""One decision owner, absolute monotonic expiry and latched abort. Fixture only."""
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

def boundaries(c):
    tests=[
        ('cool_minus_1ns',-1,reading(85),'resume'),
        ('cool_equal',0,reading(85),'deadline'),
        ('cool_plus_1ns',1,reading(85),'deadline'),
        ('late_cool',240_000_000,reading(60),'deadline'),
        ('cross_before_signal',-1,reading(84),'deadline'),
        ('still_warm',-1,reading(86),'hold'),
        ('warm_equal',0,reading(86),'deadline'),
        ('timer_only',0,None,'deadline'),
        ('missing_at_expiry',0,{'junction':85},'telemetry_loss'),
        ('invalid_late',1,reading(85,mem=float('nan')),'telemetry_loss'),
        ('edge_late',1,reading(85,edge=110),'critical'),
        ('junction_equal',0,reading(110),'critical'),
        ('memory_cool',-1,reading(85,mem=108),'critical'),
        ('timer_and_critical',0,reading(85,mem=108),'critical'),
        ('timer_and_loss',0,{},'telemetry_loss'),
        ('monitor_lost',-1,None,'monitor_loss')]
    for name,offset,values,expected in tests:
        start=4_000_000_000
        now=start+LIMIT+offset
        stamps=iter((start,now,now+int(name=='cross_before_signal')))
        gate=Gate(c,lambda:next(stamps))
        signals=[]
        assert gate.event(reading(98),signal=signals.append)=='pause' and gate.deadline==start+LIMIT
        result=gate.event(values,expired=name.startswith('timer_'),monitor_lost=name=='monitor_lost',signal=signals.append)
        launched=[]
        ok=result==expected and signals==(['stop','continue'] if expected=='resume' else ['stop'])
        if expected not in ('resume','hold'):
            # The gate has never dispatched. Check admission again after a cool sample, with no previous dispatch.
            ok &= gate.event(reading(75),signal=signals.append)==expected
            ok &= not gate.dispatch(lambda:launched.append(1)) and not launched and signals==['stop']
        yield name,dict(expected=expected,observed=result,offset_ns=offset,signals=signals,passed=bool(ok))
