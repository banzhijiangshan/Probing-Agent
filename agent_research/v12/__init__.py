"""Job-scoped, read-only Probing investigator with an optional bounded VM burst."""
import time
from statistics import median
from agent.verifier.completeness import Incomplete, complete
from ..evidence import valid, STAGES
from ..v11.review import review
from ..v8.sql import Contaminated
from .lease import Gate, MAX_MS, open_pair, remaining
from .samples import STAGE, WAIT, read

SQL = "SELECT depth,func FROM python.backtrace WHERE frame_type='Python' AND depth < 96"


def _target(d):
    if d['level'] == 'verified':
        return 'sufficient'
    if d.get('resolution', {}).get('stop') in ('budget','time','invalid','conflicting'):
        return 'blocked'
    if d['reason'] != 'source_missing' or not d['missing']:
        return 'no_actionable_gap'
    k = d['answer']['late']
    gaps = d['wait_gap_ms']
    if (k not in (0,1) or d['answer']['waiter'] != 1-k or len(gaps) != 6
            or not all(valid(g) and g >= 25 for g in gaps)
            or any(x['vote'] is None for x in d['snapshot'].values())):
        return 'unreliable_direction'
    return k


class NoFrames(Incomplete):
    """Full transport receipt but at least one thread yielded no Python frames."""


def _sample(client, k):
    reply = client.call('cluster_query', sql=SQL, cluster=True, limit=193)
    complete(reply)
    meta = reply['meta']
    if meta['nodes_queried'] != 2 or meta['partial'] is not False:
        raise Incomplete('incomplete stack fanout')
    frames = [{}, {}]
    for row in reply['dataframe']['rows']:
        r, depth, name = row['_rank'], row['depth'], row['func']
        if (type(r) is not int or r not in (0,1) or type(depth) is not int or not 0 <= depth < 96
                or depth in frames[r] or not isinstance(name,str) or not name):
            raise Incomplete('invalid stack frame')
        frames[r][depth] = name.rsplit('.',1)[-1]
    if not all(frames):
        raise NoFrames('missing Python frames')
    late, peer = (set(frames[i].values()) for i in (k,1-k))
    return _classify(late, peer)


def _classify(late, peer):
    stages = {STAGE[f] for f in late if f in STAGE}
    if late & WAIT and any(f in STAGE for f in peer):
        return 'reversed'
    if len(stages) == 1 and peer & WAIT and not late & WAIT:
        return stages.pop()
    return 'unknown'


class OnDemand:
    """Use serially, with one Live session and one budget per training job."""
    def __init__(self, live, scope, directory=None, *, window_ms=450, budget_ms=1350, cooldown_s=1., mode="vm"):
        if mode not in ("vm","sample") or (mode == "sample" and valid(window_ms) and window_ms < 200):
            raise ValueError("invalid sampler or budget")
        self.mode = mode
        if (live.expected != 2 or not scope or type(window_ms) is not int or not 50 <= window_ms <= MAX_MS
                or not valid(budget_ms) or not valid(cooldown_s)):
            raise ValueError('invalid trace budget or job')
        self.live, self.scope, self.directory = live, scope, directory
        self.window, self.left, self.cooldown = window_ms, budget_ms, cooldown_s
        self.next = self.last = 0

    def diagnose(self, reference, segment, *, age=60.):
        try:
            d = review(self.live, self.scope, reference=reference, segments=[segment], age=age)[segment]
        except (Incomplete, OSError, RuntimeError, KeyError, IndexError, TypeError) as exc:
            reason = 'observer_exposure' if isinstance(exc, Contaminated) else 'invalid_evidence'
            d = dict(segment=segment, level='unknown', reason=reason,
                     answer=dict(late=None,waiter=None,stages=[]), failure=type(exc).__name__)
        return dict(d, burst=self.escalate(d))

    def investigate(self, engine, source, reference, *, plan, **options):
        """Use the frozen online policy first. The burst has a separate explicit time allowance."""
        from ..v11 import investigate
        if source.scope != self.scope or source.client is not self.live.client:
            raise ValueError('wrong trace scope or MCP session')
        self.live.check()
        d = investigate(engine, source, reference, plan=plan, **options)
        if (not plan['detail'] or not d['missing'] or
                source.elapsed() + self.window > plan['limits']['deadline_ms']):
            status = 'sufficient' if d['level'] == 'verified' else 'blocked'
            burst = dict(status=status, queries=0, observations=[], hint=None, remaining_ms=self.left)
        else:
            burst = self.escalate(d)
        return dict(d, burst=burst, total_ms=source.elapsed())

    def escalate(self, d):
        """Supplement a same-job decision. New samples only describe the follow-up."""
        report = dict(queries=0, observations=[], hint=None, remaining_ms=self.left)
        k = _target(d)
        if type(k) is not int:
            return dict(report, status=k)
        if self.directory is None:
            return dict(report, status='disabled')
        if self.left < self.window:
            return dict(report, status='budget')
        if d['segment'] <= self.last or time.monotonic() < self.next:
            return dict(report, status='cooldown')
        self.last = d['segment']
        self.left -= self.window
        report.update(remaining_ms=self.left, target=k, status='inconclusive')
        start = time.monotonic()
        end = start + self.window/1000
        client = self.live.client
        timeout = client.timeout
        try:
            client.timeout = min(timeout, remaining(end))
            self.live.check()
            if self.mode == 'sample':
                with open_pair(self.directory, self.scope, self.last, end, mode='sample'):
                    pass  # Both ranks stop and acknowledge publication before SQL.
                client.timeout = min(timeout, remaining(end))
                report['queries'] += 1
                pairs = read(client, self.scope, self.last, start, end)
                obs = [_classify(pair[k],pair[1-k]) for pair in pairs]
                report['observations'] = obs
                hits = [s for s in obs if s in STAGES]
                if 'reversed' in obs or len(set(hits))>1 or not set(hits)<=set(d['missing']):
                    report.update(status='conflicting')
                elif len(hits)>=3:
                    report.update(status='corroborated', hint=hits[0])
            else:
                self._vm(d, k, client, timeout, end, report)
            client.timeout = min(timeout, remaining(end))
            self.live.check()
            remaining(end)
        except TimeoutError:
            report.update(status='timeout', hint=None)
        except (ValueError,KeyError,TypeError,IndexError,AttributeError):
            report.update(status='incomplete', hint=None)
        except (OSError,RuntimeError):
            report.update(status='unavailable', hint=None)
        finally:
            client.timeout = timeout
            self.next = time.monotonic() + self.cooldown
            report['elapsed_ms'] = 1000*(time.monotonic()-start)
        return report

    def _vm(self, d, k, client, timeout, end, report):
        with open_pair(self.directory, self.scope, self.last, end):
            # An already-open blocking call has no entry in a newly enabled VM tracer.
            settle = min(.12, self.window / 3000, .015 + median(d['wait_gap_ms']) / 1000)
            for i in range(5):
                pause = settle if not i else (.013, .027, .009)[i%3]
                if remaining(end) < pause + .025:
                    break
                time.sleep(pause)
                client.timeout = min(timeout, remaining(end))
                report['queries'] += 1
                try:
                    seen = _sample(client,k)
                except NoFrames:
                    report['observations'].append('empty')
                    report.update(status='incomplete')
                    continue
                remaining(end)
                report['observations'].append(seen)
                hits = [s for s in report['observations'] if s in STAGES]
                if (seen == 'reversed' or len(set(hits)) > 1 or
                        seen in STAGES and seen not in d['missing']):
                    report.update(status='conflicting')
                    break
                if len(report['observations']) >= 3 and not hits:
                    break
                if len(hits) >= 2:
                    report.update(status='corroborated', hint=hits[0])
                    break
