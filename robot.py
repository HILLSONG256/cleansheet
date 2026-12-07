"""
CleanSheet auto-updater ("the robot") - multi-league.
Pure standard library. Fetches fixtures+odds for many leagues from the-odds-api,
predicts each with the right model, and rewrites index.html.
If a league fetch fails it's skipped (others still update). If nothing updates at
all, the site is left unchanged.

Local test:  python robot.py --mock soccer_epl=/path/to/epl.json
Live run:    THE_ODDS_API_KEY=xxxx python robot.py
"""
import json, re, os, sys, math, datetime, unicodedata, difflib, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

# key, site-code, display name, model, API region, candidate divisions ([] = all European)
EU = ['E0','E1','E2','SP1','SP2','I1','I2','D1','D2','F1','F2','P1','B1','N1','SC0','SC1','T1','G1']
# every European division we actually hold data for — used to match cup (UCL/UEL/UECL) teams
EUROPE = ['E0','E1','E2','E3','EC','SP1','SP2','I1','I2','F1','F2','T1','P1','N1','B1','D1','D2',
          'SC0','SC1','SC2','SC3','G1','ROM','POL','SWE','RUS','NOR','SUI','DEN','AUT','IRL','FIN']
# GREEN-WEIGHTED LINEUP: 11 fully auto-gradable European leagues (~22 credits/run).
# Every division here is in football-data.co.uk, so every pick resolves to a
# green/red — nothing sits "pending" forever. Deliberately EXCLUDED because they
# CANNOT be graded (football-data doesn't carry them) and would clog the board:
#   CL / Europa / Conference, and all non-European leagues (also no shots data).
# Last field = board mode:
#   "full" -> predictable leagues: show + grade Home/Draw/Away AND Over/Under
#   "ou"   -> draw-heavy leagues (reds on 1X2): show + grade Over/Under 2.5 ONLY
LEAGUES = [
  ("soccer_epl","E0","Premier League","eu","uk",['E0','E1'],"full"),
  ("soccer_spain_la_liga","SP1","La Liga","eu","uk",['SP1','SP2'],"full"),
  ("soccer_germany_bundesliga","D1","Bundesliga","eu","uk",['D1','D2'],"full"),
  ("soccer_france_ligue_one","F1","Ligue 1","eu","uk",['F1','F2'],"full"),
  ("soccer_portugal_primeira_liga","P1","Primeira Liga","eu","uk",['P1'],"full"),
  ("soccer_netherlands_eredivisie","N1","Eredivisie","eu","uk",['N1'],"full"),
  ("soccer_spl","SC0","Scottish Premiership","eu","uk",['SC0','SC1'],"full"),
  ("soccer_italy_serie_a","I1","Serie A","eu","uk",['I1','I2'],"ou"),
  ("soccer_belgium_first_div","B1","Belgian Pro League","eu","uk",['B1'],"ou"),
  ("soccer_greece_super_league","G1","Super League Greece","eu","uk",['G1'],"ou"),
  ("soccer_turkey_super_league","T1","Super Lig","eu","uk",['T1'],"ou"),
]

OVERRIDE = {
  "Nottingham Forest":"Nott'm Forest","Manchester United":"Man United","Manchester City":"Man City",
  "Leeds United":"Leeds","Coventry City":"Coventry","Ipswich Town":"Ipswich","Hull City":"Hull",
  "Brighton and Hove Albion":"Brighton","Newcastle United":"Newcastle","Tottenham Hotspur":"Tottenham",
  "West Ham United":"West Ham","Wolverhampton Wanderers":"Wolves","Sheffield United":"Sheffield United",
  "Paris Saint Germain":"Paris SG","Borussia Dortmund":"Dortmund","Bayer Leverkusen":"Leverkusen",
  "Borussia Monchengladbach":"M'gladbach","Atletico Madrid":"Ath Madrid","Athletic Bilbao":"Ath Bilbao",
  "Real Sociedad":"Sociedad","Real Betis":"Betis","Inter Milan":"Inter","AC Milan":"Milan",
  "Rayo Vallecano":"Vallecano","Celta Vigo":"Celta","Deportivo La Coruna":"La Coruna",
  "LA Galaxy":"Los Angeles Galaxy","Atlanta United FC":"Atlanta Utd",
  "Atletico Mineiro":"Atletico-MG","Athletico Paranaense":"Athletico-PR","America Mineiro":"America MG",
  "Botafogo":"Botafogo RJ","Vasco da Gama":"Vasco","Guadalajara":"Guadalajara Chivas",
}
# generic words that shouldn't drive a match on their own
WEAK = {'united','city','town','real','deportivo','sporting','atletico','club','junior','juniors','fc'}

def load(f): return json.load(open(os.path.join(HERE, f)))
def norm(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii','ignore').decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    drop = {'fc','cf','sc','ac','afc','cd','ud','sd','club','de','do','da','del','calcio','ssc',
            'as','us','if','bk','fk','sv','vfl','vfb','tsg','rc','rcd','cp','sk','ca','aa','ec','fk'}
    s = " ".join(w for w in s.split() if w not in drop)
    return re.sub(r"\s+", " ", s).strip()

def softmax(v):
    m = max(v); e = [math.exp(x-m) for x in v]; s = sum(e); return [x/s for x in e]

def prob(model, vals):
    feats = model['feats']
    z = [(vals[f]-model['mean'][i])/model['scale'][i] for i,f in enumerate(feats)]
    logits = [sum(z[j]*model['coef'][c][j] for j in range(len(feats))) + model['intercept'][c]
              for c in range(len(model['classes']))]
    return dict(zip(model['classes'], softmax(logits)))

def predict(model, vals):
    p = prob(model, vals)
    return [round(p.get('H',0),3), round(p.get('D',0),3), round(p.get('A',0),3)]

def feats_ou(sh, sa):
    rh, ra = sh['roll'], sa['roll']            # [sf, sa, gf, ga]
    if None in (sh['form'], sa['form'], rh[2], rh[3], ra[2], ra[3]): return None
    hgf, hga, agf, aga = rh[2], rh[3], ra[2], ra[3]
    return {'form_diff':sh['form']-sa['form'],'gf_sum':hgf+hga+agf+aga,'gf_att':hgf-aga,
            'gf_def':agf-hga,'h_gf':hgf,'h_ga':hga,'a_gf':agf,'a_ga':aga}

def feats_for(kind, sh, sa):
    rh, ra = sh['roll'], sa['roll']            # [sf, sa, gf, ga]
    if kind == 'eu':
        if None in (sh['elo'], sa['elo'], sh['form'], sa['form'], rh[0], rh[1], ra[0], ra[1]):
            return None
        return {'elo_diff':sh['elo']-sa['elo'],'form_diff':sh['form']-sa['form'],
                'sot_att':rh[0]-ra[1],'sot_def':ra[0]-rh[1],'gf_att':rh[2]-ra[3],'gf_def':ra[2]-rh[3],
                'h_sf':rh[0],'h_sa':rh[1],'a_sf':ra[0],'a_sa':ra[1]}
    if None in (sh['form'], sa['form'], rh[2], rh[3], ra[2], ra[3]):
        return None
    return {'form_diff':sh['form']-sa['form'],'gf_att':rh[2]-ra[3],'gf_def':ra[2]-rh[3],
            'h_gf':rh[2],'h_ga':rh[3],'a_gf':ra[2],'a_ga':ra[3]}

class Matcher:
    def __init__(self, state, divs):
        self.state = state
        pool = [t for t in state if (not divs or state[t].get('div') in divs)]
        self.cands = []
        for t in pool:
            nt = norm(t)
            if nt: self.cands.append((t, nt, set(nt.split())))
    def find(self, api_name):
        if api_name in OVERRIDE and OVERRIDE[api_name] in self.state:
            return OVERRIDE[api_name]
        na = norm(api_name); ta = set(na.split())
        if not ta: return None
        best, bs = None, 0.0
        for name, nt, tc in self.cands:
            if nt == na: return name
            shared = ta & tc
            strong = shared - WEAK
            r = difflib.SequenceMatcher(None, na, nt).ratio()
            if shared:
                big = max(len(w) for w in shared)
                subset = tc <= ta or ta <= tc
                sc = len(strong) * 3 + len(shared) + big * 0.2 + (3 if subset else 0) + r
                if not strong and big < 5 and not subset and r < 0.7:
                    sc = 0                       # only a weak word in common -> not enough
            else:
                sc = r if r >= 0.82 else 0       # no shared token: need very close spelling
            if sc > bs: bs, best = sc, name
        return best if bs > 0 else None

def fetch(key, region):
    if '--mock' in sys.argv:
        for a in sys.argv[sys.argv.index('--mock')+1:]:
            if a.startswith(key+'='):
                return json.load(open(a.split('=',1)[1]))
        return []
    apikey = os.environ.get('THE_ODDS_API_KEY','').strip()
    if not apikey: return None
    url = (f"https://api.the-odds-api.com/v4/sports/{key}/odds/"
           f"?apiKey={apikey}&regions={region}&markets=h2h,totals&oddsFormat=decimal")
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            left = r.headers.get('x-requests-remaining')
            data = json.load(r)
        print(f"  [{key}] {len(data)} events (credits left: {left})")
        return data
    except Exception as e:
        print(f"  [{key}] skipped: {e}")
        return []

def parse_event(ev):
    hn, an = ev['home_team'], ev['away_team']
    acc = {hn: [], an: [], 'Draw': []}; over, under = [], []
    for bk in ev.get('bookmakers', []):
        for mk in bk.get('markets', []):
            if mk['key'] == 'h2h':
                for o in mk['outcomes']:
                    if o['name'] in acc: acc[o['name']].append(o['price'])
            elif mk['key'] == 'totals':
                for o in mk['outcomes']:
                    if abs(o.get('point', 0) - 2.5) < 1e-6:
                        (over if o['name'] == 'Over' else under).append(o['price'])
    if not (acc[hn] and acc[an] and acc['Draw']): return None
    avg = lambda L: sum(L) / len(L)
    ip = [1/avg(acc[hn]), 1/avg(acc['Draw']), 1/avg(acc[an])]; s = sum(ip)
    mkt = [round(x/s, 3) for x in ip]
    ou_mkt = None
    if over and under:
        po, pu = 1/avg(over), 1/avg(under); ou_mkt = round(po/(po+pu), 3)
    return hn, an, mkt, ou_mkt

def fdate(iso):
    try: return datetime.datetime.strptime(iso[:10], "%Y-%m-%d").strftime("%d %b")
    except Exception: return iso[:10]

# ---- real-results loop (free, via football-data.co.uk) ----
FD_SEASON = "2627"   # football-data.co.uk code for the 2026-27 season
FD_DIVS = {'E0','E1','E2','SP1','SP2','I1','I2','D1','D2','F1','F2','P1','N1','B1','SC0','SC1','T1','G1'}

def load_opt(f, default):
    try: return json.load(open(os.path.join(HERE, f)))
    except Exception: return default

def download_results(divs):
    import csv, io
    res = {}
    for d in divs:
        url = f"https://www.football-data.co.uk/mmz4281/{FD_SEASON}/{d}.csv"
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                text = r.read().decode('utf-8', 'ignore')
        except Exception as e:
            print(f"  [results {d}] skip: {e}"); continue
        for row in csv.DictReader(io.StringIO(text)):
            h, a, ftr = row.get('HomeTeam'), row.get('AwayTeam'), row.get('FTR')
            if h and a and ftr in ('H', 'D', 'A'):
                res[(h, a)] = {'ftr': ftr, 'hg': row.get('FTHG'), 'ag': row.get('FTAG')}
    print(f"  [results] loaded {len(res)} finished matches")
    return res

# ---- fast results via the-odds-api scores endpoint (final scores within hours of FT) ----
def fetch_scores(key, region):
    apikey = os.environ.get('THE_ODDS_API_KEY','').strip()
    if not apikey: return None
    url = (f"https://api.the-odds-api.com/v4/sports/{key}/scores/"
           f"?apiKey={apikey}&daysFrom=3&dateFormat=iso")
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            left = r.headers.get('x-requests-remaining')
            data = json.load(r)
        done = [g for g in data if g.get('completed')]
        print(f"  [{key} scores] {len(done)} completed (credits left: {left})")
        return done
    except Exception as e:
        print(f"  [{key} scores] skipped: {e}")
        return []

def scores_to_results(state, divs, games):
    """Map the-odds-api completed games -> {(canonical_home, canonical_away): {ftr,hg,ag}}."""
    mt = Matcher(state, divs); res = {}
    for g in games or []:
        sc = {s.get('name'): s.get('score') for s in (g.get('scores') or [])}
        hn, an = g.get('home_team'), g.get('away_team')
        if hn not in sc or an not in sc: continue
        try:
            hg = int(float(sc[hn])); ag = int(float(sc[an]))
        except Exception: continue
        ftr = 'H' if hg > ag else ('A' if ag > hg else 'D')
        H, A = mt.find(hn), mt.find(an)
        res[((H or hn), (A or an))] = {'ftr': ftr, 'hg': str(hg), 'ag': str(ag)}
    return res

def log_and_grade(out, data, odds_results=None):
    log = load_opt('predictions.json', [])
    seen = {p['key'] for p in log}
    for lg in out:
        mode = lg.get('mode', 'full')
        for f in lg['fixtures']:
            key = f"{f.get('iso','')}|{f['home']}|{f['away']}"
            if key in seen: continue
            ou_prob = f.get('ou_model')
            ou_pick = ('O' if ou_prob >= 0.5 else 'U') if ou_prob is not None else None
            if mode == 'ou':
                if ou_pick is None: continue          # no goals signal -> skip
                pick = None
            else:
                if f.get('nomodel'): continue
                pick = ['H', 'D', 'A'][f['model'].index(max(f['model']))]
            log.append({'key': key, 'iso': f.get('iso',''), 'date': f['date'], 'league': lg['code'],
                        'mode': mode, 'home': f['home'], 'away': f['away'], 'model': f.get('model'),
                        'market': f.get('market'), 'ou_model': ou_prob, 'ou_market': f.get('ou_market'),
                        'pick': pick, 'ou_pick': ou_pick, 'status': 'pending',
                        'result': None, 'score': None, 'ou_result': None})
            seen.add(key)
    apply_grades(log, data, odds_results)

def apply_grades(log, data, odds_results=None):
    """Grade pending predictions. odds_results (fast, from the-odds-api) wins; football-data fills gaps."""
    odds_results = odds_results or {}
    pend = {p['league'] for p in log if p['status'] == 'pending' and p['league'] in FD_DIVS}
    fd = download_results(pend) if pend else {}
    newly = 0
    for p in log:
        if p['status'] != 'pending': continue
        r = odds_results.get((p['home'], p['away'])) or fd.get((p['home'], p['away']))
        if not r: continue
        ou_res = None
        try:
            tot = int(float(r['hg'])) + int(float(r['ag']))
            ou_res = 'O' if tot > 2.5 else 'U'
        except Exception: pass
        if p.get('mode') == 'ou':
            if ou_res is None: continue               # can't grade goals without a total
            p['result'] = r['ftr']; p['score'] = f"{r['hg']}-{r['ag']}"; p['ou_result'] = ou_res
            p['status'] = 'correct' if p.get('ou_pick') == ou_res else 'wrong'
        else:
            p['result'] = r['ftr']; p['score'] = f"{r['hg']}-{r['ag']}"; p['ou_result'] = ou_res
            p['status'] = 'correct' if p['pick'] == r['ftr'] else 'wrong'
        newly += 1
    json.dump(log, open(os.path.join(HERE, 'predictions.json'), 'w'))
    graded = sorted([p for p in log if p['status'] in ('correct', 'wrong')],
                    key=lambda p: p['iso'], reverse=True)
    data['results'] = graded[:40]
    data['results_tally'] = {'n': len(graded), 'correct': sum(1 for p in graded if p['status'] == 'correct')}
    print(f"[results] {len(log)} logged, {len(graded)} graded ({newly} newly scored this run)")

def rebuild_upcoming(log):
    """Reconstruct the upcoming_leagues block from pending predictions (no API fixtures fetch needed)."""
    by_code = {}
    for p in log:
        if p['status'] != 'pending': continue
        by_code.setdefault(p['league'], []).append(p)
    out = []
    for key, code, name, kind, region, divs, mode in LEAGUES:
        rows = by_code.get(code)
        if not rows: continue
        fixtures = []
        for p in rows:
            fx = {'date': p['date'], 'iso': p.get('iso',''), 'home': p['home'], 'away': p['away'],
                  'market': p.get('market'), 'mode': p.get('mode', mode)}
            if p.get('model') is not None: fx['model'] = p['model']
            if p.get('ou_model') is not None: fx['ou_model'] = p['ou_model']
            if p.get('ou_market') is not None: fx['ou_market'] = p['ou_market']
            fixtures.append(fx)
        out.append({'code': code, 'name': name, 'mode': mode, 'fixtures': fixtures})
    return out

def grade_only():
    """Fast, cheap results-only pass: fetch final scores, grade pending, rebuild the site from the log."""
    state = load('team_state.json')
    log = load_opt('predictions.json', [])
    pend_codes = {p['league'] for p in log if p['status'] == 'pending'}
    if not pend_codes:
        print("[grade] nothing pending — done, no changes."); return
    meta = {code: (key, region, divs) for key, code, name, kind, region, divs, mode in LEAGUES}
    odds_results = {}
    for code in sorted(pend_codes):
        if code not in meta: continue
        key, region, divs = meta[code]
        games = fetch_scores(key, region)
        if games is None:
            print("THE_ODDS_API_KEY not set — leaving site unchanged."); return
        odds_results.update(scores_to_results(state, divs, games))
    data = load('base_data.json')
    data['upcoming_leagues'] = rebuild_upcoming(log)
    data['generated'] = datetime.date.today().strftime("%d %b %Y")
    apply_grades(log, data, odds_results)
    html = open(os.path.join(HERE, 'index.html')).read()
    newdata = "const DATA = " + json.dumps(data) + ";\nconst RES"
    html = re.sub(r"const DATA = .*?;\nconst RES", lambda _m: newdata, html, count=1, flags=re.S)
    open(os.path.join(HERE, 'index.html'), 'w').write(html)
    print("[grade] results updated.")

def main():
    if os.environ.get('MODE', '').strip().lower() == 'grade':
        return grade_only()
    models = {'eu': load('model_eu.json'), 'basic': load('model_basic.json'), 'ou': load('model_ou.json')}
    state = load('team_state.json')
    out = []
    for key, code, name, kind, region, divs, mode in LEAGUES:
        events = fetch(key, region)
        if events is None:
            print("THE_ODDS_API_KEY not set — leaving site unchanged."); return
        if not events: continue
        mt = Matcher(state, divs); fixtures = []
        for ev in events:
            if ev.get('sport_key') != key: continue
            c = parse_event(ev)
            if not c: continue
            hn, an, mkt, ou_mkt = c
            H, A = mt.find(hn), mt.find(an)
            row = {'date': fdate(ev.get('commence_time','')), 'iso': ev.get('commence_time','')[:10],
                   'home': (H or hn), 'away': (A or an), 'market': mkt, 'mode': mode}
            mk = kind
            vals = feats_for(kind, state[H], state[A]) if (H and A) else None
            if vals is None and H and A and kind == 'eu':   # smaller-league team lacks shots/elo
                vb = feats_for('basic', state[H], state[A])
                if vb is not None: mk, vals = 'basic', vb
            if vals is not None:
                row['model'] = predict(models[mk], vals)
            else:
                row['model'] = mkt; row['nomodel'] = True
            if H and A:
                of = feats_ou(state[H], state[A])
                if of is not None:
                    row['ou_model'] = round(prob(models['ou'], of)['O'], 3)
            if ou_mkt is not None:
                row['ou_market'] = ou_mkt
            fixtures.append(row)
        if fixtures:
            modeled = sum(1 for f in fixtures if not f.get('nomodel'))
            tag = "O/U only" if mode == "ou" else "full"
            print(f"{name}: {len(fixtures)} fixtures, {modeled} modelled [{tag}]")
            out.append({'code': code, 'name': name, 'mode': mode, 'fixtures': fixtures})
    if not out:
        print("No fixtures anywhere. Done (no changes)."); return

    data = load('base_data.json')
    data['upcoming_leagues'] = out
    data['generated'] = datetime.date.today().strftime("%d %b %Y")
    log_and_grade(out, data)
    html = open(os.path.join(HERE, 'index.html')).read()
    newdata = "const DATA = " + json.dumps(data) + ";\nconst RES"
    html = re.sub(r"const DATA = .*?;\nconst RES", lambda _m: newdata, html, count=1, flags=re.S)
    open(os.path.join(HERE, 'index.html'), 'w').write(html)
    tot = sum(len(l['fixtures']) for l in out)
    print(f"\n[done] {len(out)} leagues, {tot} fixtures written.")

if __name__ == "__main__":
    main()
