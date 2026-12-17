"""Executable acceptance contract for the separate private Page workflow.
Pure data reducer, not a direct browser or network connector.
Input is a verified, independently bounded submission segment, never a full tab.
"""
from dataclasses import dataclass,field
import hashlib,re,json,unicodedata,contextlib,sqlite3
from urllib.parse import urlsplit
URL={'source-a':'https://a.example.invalid/',
     'source-b':'https://b.example.invalid/'}
MARK=re.compile(r'^\[(?:QUALI 안건|QUALI AI 공동회의실 안건 상정|안건)\](?=\s|$)')
def canonical(x):
    return ' '.join(unicodedata.normalize('NFC',x).split())
def unique_tabs(tabs):
    found={}
    for url in tabs:
        if not isinstance(url,str) or '#' in url:continue
        for who,expected in URL.items():
            if url.partition('?')[0]==expected:found.setdefault(who,url)
    return found
def key(who,ref,revision):
    """Stable source + distinct origin + ordinal. Content is evidence, never the identity."""
    return fingerprint([URL[who],who,ref,revision])
def fingerprint(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def token(s):
    return isinstance(s,str) and bool(s) and s==s.strip() and not any(unicodedata.category(c).startswith('C') for c in s)
def exact(s):
    # Do not collapse spaces inside technical values or rewrite case, sign, exponent, or units.
    return unicodedata.normalize('NFC',s.replace('\r\n','\n')).strip()
class Hold(Exception):pass
def require(v,reason):
    if not v:raise Hold(reason)
def status(*,scheduled=None,started=None,completed=False,verified=False,new=None,issue=None):
    """No run, no source access, no receipts and no evidence are different states."""
    if scheduled is False and started is True: return '직접 확인'
    if scheduled is True and started is False:return '예약 미실행'
    if started is not True:return '예약 실행 미확인'
    if issue:return '조회 실패' if issue in ('AUTH','BROWSER','SOURCE','READ') else '접수 확인 보류'
    if completed is not True:return '점검 진행 또는 중단'
    if verified is not True or type(new) is not int or new<0:return '접수 확인 보류'
    return '새 안건 '+str(new)+'건'

@dataclass
class Channel:
    last_ok:str=''
    checkpoint:str=''
    checked:str=''
    outage:str=''
    added:object=None

@dataclass
class Session:
    channels:dict=field(default_factory=lambda:{n:Channel() for n in URL})
    def mark(self,who,t,code='',end='',added=None):
        c=self.channels[who]
        shared=code=='BROWSER' and any(q.outage==code for q in self.channels.values())
        notify=bool(code and c.outage!=code and not shared)
        c.checked=t;c.outage=code;c.added=added
        if not code:c.last_ok=t;c.checkpoint=end
        return notify
    def reduce(self,who,t,evidence,store):
        if who not in URL:return 'SOURCE',False
        def fail(s):return s,self.mark(who,t,s)
        e=evidence
        try:
            require(isinstance(e,dict) and token(t),'INPUT')
            if e.get('error'):return fail(str(e['error']))
            require(who in unique_tabs([e.get('url')]) and e.get('identity') is True,'SOURCE')
            require(token(e.get('from')) and token(e.get('end')) and token(e.get('run'))
                     and e.get('contiguous') is True and e.get('latest') is True
                     and e.get('complete') is True and isinstance(e.get('rows'),list),'GAP')
            require(e['from']==self.channels[who].checkpoint,'GAP')
            # Input must be a complete, counted candidate set. Never silently skip a malformed candidate.
            require(type(e.get('expected')) is int and len(e['rows'])==e['expected'],'COUNT')
            if not e['rows']:require(e.get('empty_confirmed') is True,'UNPROVEN_EMPTY')
            else:require(e['from']!=e['end'],'NO_PROGRESS')
            rows=[];ids=set()
            for row in e['rows']:
                require(isinstance(row,dict) and row.get('role')=='assistant' and row.get('kind')=='submitted'
                       and row.get('bounded') is True and row.get('cleared') is True,'REVIEW')
                ref,rev=row.get('ref'),row.get('revision')
                require(token(ref) and type(rev) is int and 0<rev<2**63 and row.get('identified') is True,'IDENTITY')
                title,body=row.get('title'),row.get('body')
                require(all(isinstance(v,str) and v.strip() for v in (title,body))
                        and (MARK.match(title.strip()) or MARK.match(body.strip())),'REVIEW')
                k=key(who,ref,rev)
                require(k not in ids,'DUPLICATE')
                ids.add(k)
                rows.append((ref,rev,title,body,k,fingerprint([exact(title),exact(body)])))
            if store.owner_private() is not True:return 'PRIVATE',False
            n=store.save_and_read(who,e['from'],e['end'],rows)
            require(type(n) is int and 0<=n<=len(rows),'VERIFY')
            return 'OK',self.mark(who,t,end=e['end'],added=n)
        except Hold as ex:return fail(str(ex))
        except (OSError,sqlite3.Error,ValueError,TypeError,OverflowError):return fail('READ')

class Ledger:
    """Private local reference for complete segments. Never connects to a live account.
    Stage rows and the previous anchor in one transaction, read using a new connection,
    then compare and swap progress. Interrupted batches MUST be replayed before advancing.
    """
    def __init__(self,path,*,private,after_stage=None):
        self.path=path;self.safe=private;self.after_stage=after_stage
        with self.db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS head(who TEXT PRIMARY KEY, anchor TEXT NOT NULL, root TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pending(who TEXT PRIMARY KEY, batch TEXT NOT NULL, added INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS record(
              seq INTEGER PRIMARY KEY,who TEXT NOT NULL,ref TEXT NOT NULL,rev INTEGER NOT NULL CHECK(rev>=1),
              title TEXT NOT NULL,body TEXT NOT NULL,k TEXT NOT NULL UNIQUE,digest TEXT NOT NULL,
              UNIQUE(who,ref,rev));
            CREATE TRIGGER IF NOT EXISTS no_edit BEFORE UPDATE ON record BEGIN SELECT RAISE(ABORT,'immutable'); END;
            CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON record BEGIN SELECT RAISE(ABORT,'immutable'); END;
            """)
    def owner_private(self):
        # Local binding established once by the caller. Never issues remote permission queries.
        return self.safe
    @contextlib.contextmanager
    def db(self):
        with contextlib.closing(sqlite3.connect(self.path,timeout=4,isolation_level=None)) as db:
            db.execute('PRAGMA synchronous=FULL')
            with db:
                db.execute('BEGIN IMMEDIATE')
                yield db
    def init(self,who,anchor):
        require(who in URL and token(anchor),'ANCHOR')
        with self.db() as db:
            db.execute('INSERT OR IGNORE INTO head VALUES(?,?,?)',(who,anchor,fingerprint([])))
        return self.position(who)
    def position(self,who):
        with self.db() as db:
            q=db.execute('SELECT anchor FROM head WHERE who=?',(who,)).fetchone()
            return q[0] if q else ''
    def records(self,db,who):
        return db.execute('SELECT ref,rev,title,body,k,digest FROM record WHERE who=? ORDER BY seq',(who,)).fetchall()
    def check(self,db,who,start):
        state=db.execute('SELECT anchor,root FROM head WHERE who=?',(who,)).fetchone()
        require(state and state[0]==start,'STALE')
        return state[1]
    def save_and_read(self,who,start,end,rows):
        batch=fingerprint([who,start,end,rows])
        with self.db() as db:
            root=self.check(db,who,start)
            pending=db.execute('SELECT batch,added FROM pending WHERE who=?',(who,)).fetchone()
            old=self.records(db,who)
            if pending:
                require(pending[0]==batch,'REPLAY_REQUIRED')
                added=pending[1]
                require(0<=added<=len(rows) and added<=len(old),'VERIFY')
                old=old[:len(old)-added]
            require(root==fingerprint(old),'HISTORY')
            known={(r[0],r[1]):r for r in old}
            last={}
            for ref,rev,*_ in old:last[ref]=max(last.get(ref,0),rev)
            fresh=[]
            for row in rows:
                ref,rev,title,body,k,digest=row
                if (ref,rev) in known:
                    require(known[ref,rev][4:]==(k,digest),'CONFLICT')
                    continue
                require(rev==last.get(ref,0)+1,'REVISION_GAP')
                last[ref]=rev;fresh.append(row)
            if pending:require(added==len(fresh),'VERIFY')
            else:
                added=len(fresh)
                db.executemany('INSERT INTO record(who,ref,rev,title,body,k,digest) VALUES(?,?,?,?,?,?,?)',
                               ((who,*row) for row in fresh))
                db.execute('INSERT INTO pending VALUES(?,?,?)',(who,batch,added))
            expected=old+fresh
        if self.after_stage:self.after_stage()
        with self.db() as db:
            require(self.check(db,who,start)==root,'STALE')
            require(db.execute('SELECT batch,added FROM pending WHERE who=?',(who,)).fetchone()==(batch,added),'VERIFY')
            found=self.records(db,who)
            require(found==expected and self.owner_private() is True,'VERIFY')
            for ref,rev,title,body,k,digest in found:
                require(k==key(who,ref,rev) and digest==fingerprint([exact(title),exact(body)]),'VERIFY')
            require(db.execute('UPDATE head SET anchor=?,root=? WHERE who=? AND anchor=? AND root=?',
                              (end,fingerprint(found),who,start,root)).rowcount==1,'STALE')
            db.execute('DELETE FROM pending WHERE who=?',(who,))
        return added
