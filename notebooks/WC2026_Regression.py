# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "synapse_pyspark"
# META   },
# META   "dependencies": {
# META     "lakehouse": {
# META       "default_lakehouse": "{{LAKEHOUSE_ID}}",
# META       "default_lakehouse_name": "WorldCup2026_LH",
# META       "default_lakehouse_workspace_id": "{{WORKSPACE_ID}}"
# META     }
# META   }
# META }

# CELL ********************

# REGRESSION / PREDICTION NOTEBOOK ------------------------------------------
# Fills, for every UNDECIDED knockout slot, the single most likely team to
# ADVANCE there (potential_team1 / potential_team2). Method:
#   1. Train a logistic-regression P(win) model on historical international
#      results (current form, Elo seeding, climate-adaptability, neutral venue).
#   2. Monte-Carlo simulate the remaining group stage + the whole knockout tree
#      using that model; for each slot pick the team that fills it most often.
# Model-only external sources (single-source rule relaxed for ML inputs):
#   - martj42/international_results (historical results -> Elo + form + training)
#   - static climate lookups (host-city + nation averages)
# FIFA API stays the source of fixtures / teams / bracket structure / results.
PBI_WORKSPACE_ID = "{{WORKSPACE_ID}}"
PBI_DATASET_ID   = "{{SEMANTIC_MODEL_ID}}"
FIFA_URL    = "https://api.fifa.com/api/v3/calendar/matches?idCompetition=17&idSeason=285023&count=500&language=en"
RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
N_SIMS = 3000

import urllib.request, io, json, math, random, re, html as _html
import pandas as pd, numpy as np
from collections import defaultdict, Counter
from pyspark.sql import functions as F, types as T
from sklearn.linear_model import LogisticRegression
random.seed(42); np.random.seed(42)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- Static climate + team-name normalisation ------------------------------
# Host-city June/July averages (deg C, relative humidity %).
HOST_CLIMATE = {
 "Atlanta":(27,70),"Boston":(22,65),"Dallas":(30,62),"Guadalajara":(21,65),
 "Houston":(29,74),"Kansas City":(26,64),"Los Angeles":(22,65),"Mexico City":(17,70),
 "Miami":(29,76),"Monterrey":(30,60),"New Jersey":(24,64),"Philadelphia":(25,65),
 "San Francisco Bay Area":(19,70),"Seattle":(19,62),"Toronto":(22,67),"Vancouver":(18,70)}
# Nation home climate (annual mean deg C, humidity %) -> "what teams are used to".
NATION_CLIMATE = {
 "Brazil":(25,80),"Argentina":(15,65),"Uruguay":(17,75),"Colombia":(24,75),"Ecuador":(21,85),
 "Mexico":(21,60),"United States":(12,65),"Canada":(5,70),"England":(10,80),"France":(12,75),
 "Spain":(15,65),"Germany":(9,78),"Italy":(14,70),"Netherlands":(10,80),"Portugal":(16,70),
 "Belgium":(10,80),"Croatia":(12,70),"Switzerland":(9,75),"Denmark":(8,80),"Poland":(8,78),
 "Austria":(8,75),"Serbia":(11,70),"Senegal":(28,70),"Nigeria":(27,80),"Ghana":(27,80),
 "Ivory Coast":(27,80),"Cameroon":(25,80),"Morocco":(18,65),"Tunisia":(20,60),"Algeria":(18,60),
 "Egypt":(22,50),"South Africa":(17,65),"Japan":(15,70),"South Korea":(13,70),"Iran":(17,45),
 "Saudi Arabia":(25,40),"Qatar":(27,55),"Australia":(22,60),"Costa Rica":(24,85),"Panama":(27,85),
 "Honduras":(25,80),"Jamaica":(27,80),"Paraguay":(23,70),"Peru":(19,80),"Chile":(14,70),
 "Wales":(10,80),"Scotland":(8,82),"Republic of Ireland":(9,82),"Norway":(5,78),"Sweden":(7,78),
 "Czech Republic":(9,75),"Turkey":(14,60),"Greece":(18,60),"Ukraine":(9,75),"Russia":(5,75),
 "New Zealand":(13,80),"Uzbekistan":(15,50),"Jordan":(18,50),"Iraq":(23,40),"United Arab Emirates":(28,45),
 "Cape Verde":(24,70),"Mali":(29,40),"Burkina Faso":(28,45),"DR Congo":(25,80),"Zambia":(21,65),
 "Venezuela":(26,80),"Bolivia":(16,60),"Curacao":(28,76),"Trinidad and Tobago":(27,80),
 "Bulgaria":(11,72),"Hungary":(11,72),"Romania":(10,74),"Slovenia":(10,75),"Slovakia":(9,75),
 "Finland":(5,80),"Iceland":(5,80),"Albania":(15,68),"Bosnia and Herzegovina":(11,70),
 "North Macedonia":(12,68),"Montenegro":(13,68),"Georgia":(13,70),"Armenia":(11,60),"Azerbaijan":(15,60),
 "Israel":(20,60),"China":(14,65),"Thailand":(28,75),"Vietnam":(25,80),"India":(25,60),
 "Kuwait":(26,35),"Oman":(28,55),"Bahrain":(27,60),"Angola":(22,75),"Mozambique":(24,75),
 "Kenya":(20,70),"Uganda":(22,75),"Tanzania":(23,75),"Gabon":(26,82),"Guinea":(26,80),
 "Benin":(28,78),"Togo":(28,78),"Madagascar":(22,75),"Namibia":(20,45),"El Salvador":(25,75),
 "Guatemala":(20,75),"Haiti":(27,78),"Dominican Republic":(26,80),"Suriname":(27,80),"Guyana":(27,80),
 "Estonia":(6,80),"Latvia":(7,80),"Lithuania":(7,80),"Belarus":(7,78),"Moldova":(10,74),
 "Cyprus":(19,60),"Malta":(19,73),"Luxembourg":(9,78)}
DEFAULT_CLIMATE=(15,65)
# FIFA display name -> canonical (matches martj42 + NATION_CLIMATE keys)
NAME_FIX = {
 "Korea Republic":"South Korea","Korea DPR":"North Korea","IR Iran":"Iran","USA":"United States",
 "China PR":"China","C\u00f4te d'Ivoire":"Ivory Coast","Cabo Verde":"Cape Verde","T\u00fcrkiye":"Turkey",
 "Czechia":"Czech Republic","Cura\u00e7ao":"Curacao","Republic of Ireland":"Republic of Ireland",
 "Bosnia and Herzegovina":"Bosnia and Herzegovina","North Macedonia":"North Macedonia",
 "DR Congo":"DR Congo","Congo DR":"DR Congo"}
def canon(t): return NAME_FIX.get(t, t) if t else t
def nat_clim(t): return NATION_CLIMATE.get(canon(t), DEFAULT_CLIMATE)
def city_clim(c): return HOST_CLIMATE.get(c, DEFAULT_CLIMATE)
def clim_dist(a,b): return math.sqrt(((a[0]-b[0])/15.0)**2 + ((a[1]-b[1])/30.0)**2)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- Train logistic-regression P(win) on historical results ----------------
raw=urllib.request.urlopen(urllib.request.Request(RESULTS_URL,headers={"User-Agent":"Mozilla/5.0"}),timeout=120).read().decode("utf-8")
hist=pd.read_csv(io.StringIO(raw)).dropna(subset=["home_score","away_score"])
hist["date"]=pd.to_datetime(hist["date"]); hist=hist.sort_values("date").reset_index(drop=True)

elo=defaultdict(lambda:1500.0); form=defaultdict(list)
K=30; HOME_ADV=60
def exp_score(ra,rb): return 1.0/(1.0+10**((rb-ra)/400.0))
recs=[]
for r in hist.itertuples():
    h,a=r.home_team,r.away_team; hs,as_=r.home_score,r.away_score
    neutral=1 if (str(r.neutral).lower()=="true" or r.neutral is True) else 0
    venue=nat_clim(r.country); ha=0 if neutral else HOME_ADV
    eh=elo[h]; ea=elo[a]; p_h=exp_score(eh+ha,ea)
    fh=(sum(form[h])/(3*len(form[h]))) if form[h] else 0.5
    fa=(sum(form[a])/(3*len(form[a]))) if form[a] else 0.5
    cad=clim_dist(nat_clim(h),venue)-clim_dist(nat_clim(a),venue)
    if hs>as_: res=1.0; ph,pa=3,0
    elif hs<as_: res=0.0; ph,pa=0,3
    else: res=0.5; ph,pa=1,1
    recs.append((eh-ea,fh-fa,cad,neutral,res))
    elo[h]=eh+K*(res-p_h); elo[a]=ea+K*((1-res)-(1-p_h))
    for t,p in ((h,ph),(a,pa)): form[t].append(p); form[t][:]=form[t][-5:]

feat=pd.DataFrame(recs,columns=["elo_diff","form_diff","clim_diff","neutral","res"])
dec=feat[feat.res!=0.5]
MODEL=LogisticRegression(max_iter=2000).fit(dec[["elo_diff","form_diff","clim_diff","neutral"]].values, dec["res"].values.astype(int))
W=MODEL.coef_[0]; B0=float(MODEL.intercept_[0])
ELO_HIST={t:v for t,v in elo.items()}
FORM_HIST={t:(sum(v)/(3*len(v)) if v else 0.5) for t,v in form.items()}
print("trained on",len(dec),"matches | acc",round(MODEL.score(dec[["elo_diff","form_diff","clim_diff","neutral"]].values,dec["res"].values.astype(int)),3),
      "| coef",dict(zip(["elo_diff","form_diff","clim_diff","neutral"],W.round(4))),"| b",round(B0,3))

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- Read FIFA venues + Fabric tables, build per-team model features --------
FEED=json.load(urllib.request.urlopen(urllib.request.Request(FIFA_URL,headers={"User-Agent":"Mozilla/5.0","Accept":"application/json"}),timeout=90))["Results"]
def first_desc(x): return x[0]["Description"] if isinstance(x,list) and x and isinstance(x[0],dict) else (x if isinstance(x,str) else None)
CITY_OF={int(m["MatchNumber"]):first_desc((m.get("Stadium") or {}).get("CityName")) for m in FEED}

gs=spark.table("group_standings").select("team","group_id","points","gd","gf").collect()
GROUPS=defaultdict(list); GSTATE={}
for r in gs:
    GROUPS[r["group_id"]].append(r["team"])
    GSTATE[r["team"]]={"pts":int(r["points"] or 0),"gd":int(r["gd"] or 0),"gf":int(r["gf"] or 0)}
fg=spark.table("fact_group_match").select("match_id","group_id","home","away","status").collect()
REMAIN=defaultdict(list)
for r in fg:
    if r["status"]!="PLAYED" and r["home"] and r["away"]:
        REMAIN[r["group_id"]].append((int(r["match_id"]),r["home"],r["away"]))

ALL_TEAMS=set(GSTATE)
ELO_WC={t:ELO_HIST.get(canon(t),1500.0) for t in ALL_TEAMS}
FORM_WC={t:FORM_HIST.get(canon(t),0.5)   for t in ALL_TEAMS}
TCLIM_WC={t:nat_clim(t) for t in ALL_TEAMS}
def reg(t):  # register a team that may first appear in knockout rows
    if t and t not in ELO_WC:
        ELO_WC[t]=ELO_HIST.get(canon(t),1500.0); FORM_WC[t]=FORM_HIST.get(canon(t),0.5); TCLIM_WC[t]=nat_clim(t)

_pcache={}
def pwin(a,b,clim):
    key=(a,b,clim)
    if key in _pcache: return _pcache[key]
    reg(a); reg(b)
    ed=ELO_WC[a]-ELO_WC[b]; fd=FORM_WC[a]-FORM_WC[b]
    cd=clim_dist(TCLIM_WC[a],clim)-clim_dist(TCLIM_WC[b],clim)
    z=B0+W[0]*ed+W[1]*fd+W[2]*cd+W[3]*1
    v=1.0/(1.0+math.exp(-z)); _pcache[key]=v; return v

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- Monte-Carlo: simulate groups + knockout, tally slot occupants ----------
BR=[r.asDict() for r in spark.table("bracket_match").collect()]
for r in BR:
    reg(r.get("team1")); reg(r.get("team2"))
BYNO={r["match_no"]:r for r in BR}
ORDER=["R32","R16","QF","SF","FINAL"]
KO=sorted([r for r in BR if r["round"] in ORDER], key=lambda x:(ORDER.index(x["round"]),x["match_no"]))

def parse_ph(ph):
    if not ph: return None
    if ph[0] in "123" and ph[1:].isalpha() and len(ph)>=2: return ("grp",int(ph[0]),list(ph[1:]))
    m=re.fullmatch(r"W(\d+)",ph)
    if m: return ("win",int(m.group(1)))
    m=re.fullmatch(r"RU(\d+)",ph)
    if m: return ("ru",int(m.group(1)))
    return None

def one_sim():
    state={t:dict(GSTATE[t]) for t in GSTATE}; ranks={}
    for g,teams in GROUPS.items():
        for mid,h,a in REMAIN[g]:
            cl=city_clim(CITY_OF.get(mid)); p=pwin(h,a,cl)
            d=max(0.10,0.30-abs(ELO_WC[h]-ELO_WC[a])/1000.0); rr=random.random()
            if rr<d: state[h]["pts"]+=1; state[a]["pts"]+=1
            elif rr<d+(1-d)*p:
                mar=random.choice([1,1,2,2,3]); state[h]["pts"]+=3; state[h]["gd"]+=mar; state[a]["gd"]-=mar; state[h]["gf"]+=mar
            else:
                mar=random.choice([1,1,2,2,3]); state[a]["pts"]+=3; state[a]["gd"]+=mar; state[h]["gd"]-=mar; state[a]["gf"]+=mar
        ranks[g]=sorted(teams,key=lambda t:(state[t]["pts"],state[t]["gd"],state[t]["gf"],ELO_WC[t]),reverse=True)
    thirds=[(ranks[g][2],g) for g in GROUPS if len(ranks[g])>=3]
    thirds.sort(key=lambda x:(state[x[0]]["pts"],state[x[0]]["gd"],state[x[0]]["gf"],ELO_WC[x[0]]),reverse=True)
    qual=thirds[:8]; usedT=set(); winner={}; loser={}; slot={}
    def fill(ph,conf):
        if conf: return conf
        p=parse_ph(ph)
        if p is None: return None
        if p[0]=="grp":
            pos,grps=p[1],p[2]
            if pos in (1,2):
                g=grps[0]; return ranks[g][pos-1] if g in ranks and len(ranks[g])>=pos else None
            for t,g in qual:
                if g in grps and t not in usedT: usedT.add(t); return t
            return None
        if p[0]=="ru": return loser.get(p[1])
        return winner.get(p[1])
    for r in KO:
        no=r["match_no"]
        t1=fill(r["slot1_desc"], r.get("confirmed_team1")); t2=fill(r["slot2_desc"], r.get("confirmed_team2"))
        slot[(no,1)]=t1; slot[(no,2)]=t2
        if r["status"]=="PLAYED" and r.get("winner"):
            winner[no]=r["winner"]; loser[no]= t2 if r["winner"]==t1 else t1; continue
        if not t1 or not t2: winner[no]=t1 or t2; continue
        p=pwin(t1,t2,city_clim(CITY_OF.get(no))); winner[no]= t1 if random.random()<p else t2
        loser[no]= t2 if winner[no]==t1 else t1
    # third-place playoff (match 103): losers of semifinals via RU101/RU102
    if 103 in BYNO:
        third=BYNO[103]
        slot[(103,1)]=fill(third.get("slot1_desc"), third.get("confirmed_team1"))
        slot[(103,2)]=fill(third.get("slot2_desc"), third.get("confirmed_team2"))
    return slot, winner.get(104)

tally=Counter(); champC=Counter()
for _ in range(N_SIMS):
    slot,champ=one_sim()
    for k,v in slot.items():
        if v: tally[(k,v)]+=1
    if champ: champC[champ]+=1

POT={}
# ---- Build ONE consistent predicted bracket (per-round-unique, req 1+3) -------
# Step 1: most-likely R32 entrant per slot from the MC tally, distinct across the
#         32 entrants (greedy max-frequency); confirmed entrants are fixed.
r32_keys=[(no,idx) for no in BYNO if BYNO[no]["round"]=="R32" for idx in (1,2)]
entrant={}; used=set()
for no in BYNO:
    if BYNO[no]["round"]!="R32": continue
    for idx in (1,2):
        c=BYNO[no].get("confirmed_team%d"%idx)
        if c: entrant[(no,idx)]=c; used.add(c)
for cnt,k,team in sorted(((cnt,k,t) for (k,t),cnt in tally.items()
                          if k in r32_keys and k not in entrant), key=lambda x:(-x[0],x[1])):
    if k in entrant or team in used: continue
    entrant[k]=team; used.add(team)
for k in r32_keys:                              # fallback so no R32 slot is ever empty
    if k in entrant: continue
    cand=[t for c,t in sorted(((c,t) for (kk,t),c in tally.items() if kk==k and t not in used),
                              key=lambda x:(-x[0],x[1]))]
    cand+=[x.strip() for x in (BYNO[k[0]].get("team_list%d"%k[1]) or "").split(",") if x.strip()]
    cand+=[t for (kk,t) in tally if kk in r32_keys and t not in used]
    for t in cand:
        if t and t not in used: entrant[k]=t; used.add(t); break
# Step 2: deterministic advancement (higher win-prob advances) -> later rounds,
#         which keeps every round's slots distinct automatically.
ORDER=["R32","R16","QF","SF","FINAL"]
win={}; lose={}; part={}
def _ph_team(no,idx):
    r=BYNO[no]; c=r.get("confirmed_team%d"%idx)
    if c: return c
    if r["round"]=="R32": return entrant.get((no,idx))
    ph=(r["slot1_desc"] if idx==1 else r["slot2_desc"]) or ""
    mw=re.fullmatch(r"W(\d+)",ph); mr=re.fullmatch(r"RU(\d+)",ph)
    if mw: return win.get(int(mw.group(1)))
    if mr: return lose.get(int(mr.group(1)))
    return None
for rnd in ORDER:
    for no in sorted(n for n in BYNO if BYNO[n]["round"]==rnd):
        r=BYNO[no]; t1=_ph_team(no,1); t2=_ph_team(no,2); part[no]=(t1,t2)
        if r["status"]=="PLAYED" and r.get("winner"):
            win[no]=r["winner"]; lose[no]= t2 if r["winner"]==t1 else t1; continue
        if not t1 or not t2: win[no]=t1 or t2; lose[no]=None; continue
        p=pwin(t1,t2,city_clim(CITY_OF.get(no)))
        win[no]= t1 if p>=0.5 else t2; lose[no]= t2 if win[no]==t1 else t1
if 103 in BYNO: part[103]=(lose.get(101), lose.get(102))   # third-place = SF losers
for no in BYNO:
    r=BYNO[no]; tt=part.get(no,(None,None))
    POT[no]=(None if r.get("confirmed_team1") else tt[0],
             None if r.get("confirmed_team2") else tt[1])
PRED_CHAMP=win.get(104) or (champC.most_common(1)[0][0] if champC else None)
print("sims",N_SIMS,"| predicted champion:",PRED_CHAMP, "| undecided slots filled:",
      sum(1 for n,(a,b) in POT.items() for x in (a,b) if x))

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- Write potential_team1/2 back to bracket_match (preserve column types) --
pot_rows=[(int(n),p[0],p[1]) for n,p in POT.items()]
potdf=spark.createDataFrame(pot_rows, T.StructType([
    T.StructField("match_no",T.IntegerType()),
    T.StructField("potential_team1",T.StringType()),
    T.StructField("potential_team2",T.StringType())]))
_base=spark.table("bracket_match")
for _c in ("potential_team1","potential_team2"):
    if _c in _base.columns: _base=_base.drop(_c)   # idempotent: allow standalone re-runs
bm2=_base.join(potdf,"match_no","left")
bm2.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("bracket_match")

# ---- Bracket SVG: every slot shows confirmed team, else predicted (marked) --
COL_OF={"R32":0,"R16":1,"QF":2,"SF":3,"FINAL":4}
HDR={"R32":"Round of 32","R16":"Round of 16","QF":"Quarter-finals","SF":"Semi-finals","FINAL":"Final"}
rows={r['match_no']:r.asDict() for r in spark.table("bracket_match").collect() if r['round'] in COL_OF}
def _children(rec):
    out=[]
    for ph in (rec.get('slot1_desc'),rec.get('slot2_desc')):
        if ph:
            mm=re.fullmatch(r"W(\d+)",ph)
            if mm: out.append(int(mm.group(1)))
    return out
ROW_H=46; BOX_W=158; BOX_H=34; COL_W=190
SP_X=10; SUB_W=152; GRP_H=112; GROWH=18; PANEL_W=2*SUB_W+8   # group-standings panel
PAD_L=12+PANEL_W; PAD_T=46
def _leaf_order(no,seen):                       # bracket-tree order so connectors never cross
    if no in seen: return []
    seen.add(no)
    ch=[c for c in _children(rows[no]) if c in rows]
    if rows[no]['round']=="R32" or not ch: return [no]
    out=[]
    for c in ch: out+=_leaf_order(c,seen)
    return out
_root=104 if 104 in rows else max(n for n,r in rows.items() if r['round']=="FINAL")
r32=[n for n in _leaf_order(_root,set()) if rows[n]['round']=="R32"]
r32+=[n for n in sorted(rows) if rows[n]['round']=="R32" and n not in r32]
ypos={no:PAD_T+i*ROW_H+ROW_H/2 for i,no in enumerate(r32)}
for rnd in ["R16","QF","SF","FINAL"]:
    for no in sorted([n for n,r in rows.items() if r['round']==rnd]):
        ch=[c for c in _children(rows[no]) if c in ypos]
        ypos[no]=sum(ypos[c] for c in ch)/len(ch) if ch else PAD_T+8*ROW_H
def _x(no): return PAD_L+COL_OF[rows[no]['round']]*COL_W
WD=PAD_L+5*COL_W+40; HT=max(PAD_T+16*ROW_H+30, PAD_T+6*GRP_H+24)
def _esc(s,n=20):
    s="" if s is None else str(s)
    if len(s)>n: s=s[:n-1]+"\u2026"
    return _html.escape(s,quote=False)
def slot_disp(rec,idx):
    conf=rec.get("confirmed_team%d"%idx)
    if conf: return conf, False
    pot=rec.get("potential_team%d"%idx)
    if pot: return pot, True
    return None, False
P=[f"<svg xmlns='http://www.w3.org/2000/svg' width='{WD}' height='{HT}' font-family='Segoe UI, Arial' font-size='11'>"]
P.append(f"<rect width='{WD}' height='{HT}' fill='#fff'/>")
for rnd,c in COL_OF.items():
    cx=PAD_L+c*COL_W+BOX_W/2
    P.append(f"<text x='{cx:.0f}' y='{PAD_T-22}' text-anchor='middle' font-size='12' font-weight='bold' fill='#3c3c5a'>{HDR[rnd]}</text>")
# ---- Group-standings panel (current standings that drive R32, req 3) ----------
_gs=[r.asDict() for r in spark.table("group_standings").collect()]
_gm={}
for r in _gs: _gm.setdefault(r['group_id'],[]).append(r)
for g in _gm: _gm[g].sort(key=lambda r:r['rank'])
P.append(f"<text x='{SP_X}' y='{PAD_T-22}' font-size='12' font-weight='bold' fill='#3c3c5a'>Group Standings</text>")
for gi,g in enumerate(sorted(_gm)):
    gx=SP_X+(gi//6)*SUB_W; gy=PAD_T+(gi%6)*GRP_H
    P.append(f"<text x='{gx}' y='{gy:.0f}' font-size='11' font-weight='bold' fill='#282846'>Group {g}</text>")
    for lbl,lx in (("GD",118),("Pts",140)):
        P.append(f"<text x='{gx+lx}' y='{gy:.0f}' font-size='8' text-anchor='end' fill='#878791'>{lbl}</text>")
    for ri,r in enumerate(_gm[g][:4]):
        ry=gy+13+ri*GROWH; rk=r['rank']
        tc="#1b8a3a" if rk<=2 else ("#c98a00" if rk==3 else "#9a9a9a")
        P.append(f"<text x='{gx+2}' y='{ry:.0f}' font-size='10' fill='{tc}'>{rk}</text>")
        P.append(f"<text x='{gx+13}' y='{ry:.0f}' font-size='10' fill='{tc}'>{_esc(r['team'],12)}</text>")
        P.append(f"<text x='{gx+118}' y='{ry:.0f}' font-size='9' text-anchor='end' fill='#46464b'>{int(r['gd']):+d}</text>")
        P.append(f"<text x='{gx+140}' y='{ry:.0f}' font-size='9' text-anchor='end' font-weight='bold' fill='#141414'>{int(r['points'])}</text>")
for no,rec in rows.items():
    if rec['round']=="R32": continue
    px=_x(no); py=ypos[no]
    for ch in _children(rec):
        if ch not in ypos: continue
        x1=_x(ch)+BOX_W; y1=ypos[ch]; xm=(x1+px)/2
        P.append(f"<path d='M {x1:.0f} {y1:.0f} H {xm:.0f} V {py:.0f} H {px:.0f}' fill='none' stroke='#bebec8' stroke-width='1.4'/>")
for no,rec in sorted(rows.items()):
    mx=_x(no); top=ypos[no]-BOX_H/2
    P.append(f"<text x='{mx+2}' y='{top-3:.0f}' font-size='8' fill='#9aa0ad'>Match {no}</text>")
    P.append(f"<rect x='{mx}' y='{top:.0f}' width='{BOX_W}' height='{BOX_H}' rx='4' fill='#f8f9fc' stroke='#7882a0' stroke-width='1'/>")
    win=rec.get('winner')
    for idx,yoff in ((1,-BOX_H/2+13),(2,12)):
        team,predicted=slot_disp(rec,idx)
        yy=ypos[no]+yoff
        if team is None:
            P.append(f"<text x='{mx+7}' y='{yy:.0f}' fill='#969696' font-style='italic'>TBD</text>"); continue
        is_win=(win is not None and win==team)
        if predicted:
            fill="#6e5aaa"; style="italic"; weight="normal"; lab="~"+_esc(team,18)
        else:
            fill="#141414"; style="normal"; weight=("bold" if is_win else "normal"); lab=_esc(team)
        P.append(f"<text x='{mx+7}' y='{yy:.0f}' fill='{fill}' font-style='{style}' font-weight='{weight}'>{lab}</text>")
        sc=rec.get("score%d"%idx)
        if (not predicted) and sc is not None:
            P.append(f"<text x='{mx+BOX_W-7}' y='{yy:.0f}' text-anchor='end' font-weight='bold' fill='#141414'>{int(sc)}</text>")
realchamp=rows.get(104,{}).get('winner')
champ_txt=(_esc(realchamp,20) if realchamp else ("~"+_esc(PRED_CHAMP,18)+" (predicted)" if PRED_CHAMP else None))
if champ_txt:
    cfill="#c89600" if realchamp else "#6e5aaa"
    P.append(f"<text x='{_x(104)+BOX_W/2:.0f}' y='{ypos.get(104,PAD_T)+BOX_H/2+22:.0f}' text-anchor='middle' font-size='13' font-weight='bold' fill='{cfill}'>\U0001F3C6 {champ_txt}</text>")
P.append("</svg>")
_svg="".join(P)
_datauri="data:image/svg+xml;utf8,"+_svg
spark.createDataFrame([(1,_datauri)],T.StructType([T.StructField("id",T.IntegerType()),T.StructField("svg",T.StringType())])) \
     .write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("bracket_svg")
print("bracket_svg length:",len(_svg))

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- Refresh the Power BI Direct Lake semantic model -----------------------
import requests, time, notebookutils
tok = notebookutils.credentials.getToken("pbi")
hdr = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
url = f"https://api.powerbi.com/v1.0/myorg/groups/{PBI_WORKSPACE_ID}/datasets/{PBI_DATASET_ID}/refreshes"
def _refresh(): return requests.post(url, headers=hdr, json={"type": "full"})
r=_refresh()
if r.status_code not in (200,202):
    print("first refresh attempt:", r.status_code, r.text[:200], "- retrying in 60s"); time.sleep(60); r=_refresh()
print("semantic model refresh accepted:", r.status_code)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

