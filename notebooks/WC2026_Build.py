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

# PARAMETERS
# SINGLE SOURCE OF TRUTH = the official FIFA Data API. Everything below (teams,
# groups, schedule, venues, bracket structure, results) is derived from one feed:
#   https://api.fifa.com/api/v3/calendar/matches?idCompetition=17&idSeason=285023
# (men's World Cup = competition 17, 2026 edition = season 285023.)
# Nothing about teams/groups/bracket is hardcoded. Knockout slots are resolved by
# FIFA itself as they are decided; undecided slots show POTENTIAL OPPONENTS that are
# computed from FIFA's own bracket placeholders (1A, 2B, 3ABCDF, W74, RU101 ...).
FIFA_COMP = "17"
FIFA_SEASON = "285023"
FIFA_URL = f"https://api.fifa.com/api/v3/calendar/matches?idCompetition={FIFA_COMP}&idSeason={FIFA_SEASON}&count=500&language=en"


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

import urllib.request, json, re
from collections import defaultdict
from pyspark.sql import functions as F, types as T
from pyspark.sql.window import Window
spark.conf.set("spark.sql.parquet.vorder.enabled", "true")

req = urllib.request.Request(FIFA_URL, headers={"User-Agent":"Mozilla/5.0","Accept":"application/json"})
MATCHES = json.load(urllib.request.urlopen(req, timeout=90))["Results"]
print("FIFA matches pulled:", len(MATCHES))

STAGE_ROUND = {"First Stage":"GROUP","Round of 32":"R32","Round of 16":"R16",
               "Quarter-final":"QF","Semi-final":"SF","Play-off for third place":"THIRD","Final":"FINAL"}
def first_desc(x):
    return x[0]["Description"] if isinstance(x,list) and x and isinstance(x[0],dict) else (x if isinstance(x,str) else None)
def team_name(side):
    if not side: return None
    if side.get("IdTeam") and side.get("TeamName"):
        return first_desc(side["TeamName"])
    return None
def team_id(side):
    return side.get("IdTeam") if side else None
def stadium_name(m):
    s=m.get("Stadium") or {}
    return first_desc(s.get("Name")) if s.get("Name") else None
def group_letter(m):
    gn=first_desc(m.get("GroupName"))
    if gn and gn.startswith("Group "): return gn.split()[-1]
    return None


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- Teams & groups, straight from the group-stage fixtures -----------------
group_teams = defaultdict(set)        # 'A' -> {team names}
team_group = {}
id_to_name = {}
for m in MATCHES:
    if STAGE_ROUND.get(first_desc(m.get("StageName")))!="GROUP": continue
    g=group_letter(m)
    for side in ("Home","Away"):
        nm=team_name(m.get(side))
        if nm:
            group_teams[g].add(nm); team_group[nm]=g
            id_to_name[team_id(m.get(side))]=nm

dim_group = spark.createDataFrame(sorted([(g,f"Group {g}") for g in group_teams]),
                                  ["group_id","group_name"])
dim_team = spark.createDataFrame(
    sorted([(t,g,None) for g,ts in group_teams.items() for t in ts]),
    T.StructType([T.StructField("team",T.StringType()),T.StructField("group_id",T.StringType()),
                  T.StructField("strength",T.IntegerType())]))


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- Full schedule + results for ALL 104 matches (fact_schedule) ------------
sched=[]
for m in MATCHES:
    rnd=STAGE_ROUND.get(first_desc(m.get("StageName")))
    played = m.get("MatchStatus")==0
    sched.append((
        int(m["MatchNumber"]), rnd, group_letter(m), m.get("Date"), m.get("LocalDate"),
        stadium_name(m), team_name(m.get("Home")), team_name(m.get("Away")),
        m.get("PlaceHolderA"), m.get("PlaceHolderB"),
        m.get("HomeTeamScore"), m.get("AwayTeamScore"),
        m.get("HomeTeamPenaltyScore"), m.get("AwayTeamPenaltyScore"),
        "PLAYED" if played else "SCHEDULED"))
fact_schedule = spark.createDataFrame(sched, T.StructType([
    T.StructField("match_number",T.IntegerType()),T.StructField("round",T.StringType()),
    T.StructField("group_id",T.StringType()),T.StructField("date_utc",T.StringType()),
    T.StructField("local_date",T.StringType()),T.StructField("stadium",T.StringType()),
    T.StructField("home_team",T.StringType()),T.StructField("away_team",T.StringType()),
    T.StructField("home_placeholder",T.StringType()),T.StructField("away_placeholder",T.StringType()),
    T.StructField("home_score",T.IntegerType()),T.StructField("away_score",T.IntegerType()),
    T.StructField("home_pens",T.IntegerType()),T.StructField("away_pens",T.IntegerType()),
    T.StructField("status",T.StringType())]))
fact_schedule.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("fact_schedule")


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- fact_group_match (kept schema) : the 72 group fixtures -----------------
grp_matches=[m for m in MATCHES if STAGE_ROUND.get(first_desc(m.get("StageName")))=="GROUP"]
# matchday per group by chronological order (1,1,2,2,3,3)
gm=[]
for g in sorted(group_teams):
    ms=sorted([m for m in grp_matches if group_letter(m)==g], key=lambda x:x["Date"])
    for i,m in enumerate(ms):
        played=m.get("MatchStatus")==0
        gm.append((int(m["MatchNumber"]), g, i//2+1,
                   team_name(m.get("Home")), team_name(m.get("Away")),
                   m.get("HomeTeamScore") if played else None,
                   m.get("AwayTeamScore") if played else None,
                   "PLAYED" if played else "SCHEDULED",
                   m.get("Date"), stadium_name(m)))
fact_group_match = spark.createDataFrame(gm, T.StructType([
    T.StructField("match_id",T.IntegerType()),T.StructField("group_id",T.StringType()),
    T.StructField("matchday",T.IntegerType()),T.StructField("home",T.StringType()),
    T.StructField("away",T.StringType()),T.StructField("home_score",T.IntegerType()),
    T.StructField("away_score",T.IntegerType()),T.StructField("status",T.StringType()),
    T.StructField("date_utc",T.StringType()),T.StructField("stadium",T.StringType())]))
fact_group_match.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("fact_group_match")


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- Group standings (derived from FIFA results; pts/GD/GF tiebreak) --------
st=defaultdict(lambda: dict(P=0,W=0,D=0,L=0,GF=0,GA=0,Pts=0,group=None))
for t,g in team_group.items(): st[t]['group']=g
played_in_group=defaultdict(int)
for r in fact_group_match.collect():
    if r['status']!='PLAYED': continue
    h,a,hs,as_=r['home'],r['away'],r['home_score'],r['away_score']
    played_in_group[r['group_id']]+=1
    st[h]['P']+=1; st[a]['P']+=1
    st[h]['GF']+=hs; st[h]['GA']+=as_; st[a]['GF']+=as_; st[a]['GA']+=hs
    if hs>as_: st[h]['W']+=1; st[a]['L']+=1; st[h]['Pts']+=3
    elif hs<as_: st[a]['W']+=1; st[h]['L']+=1; st[a]['Pts']+=3
    else: st[h]['D']+=1; st[a]['D']+=1; st[h]['Pts']+=1; st[a]['Pts']+=1
stand_rows=[(t,d['group'],d['P'],d['W'],d['D'],d['L'],d['GF'],d['GA'],d['GF']-d['GA'],d['Pts']) for t,d in st.items()]
sdf=spark.createDataFrame(stand_rows,["team","group_id","played","won","drawn","lost","gf","ga","gd","points"])
order=[F.col("points").desc(),F.col("gd").desc(),F.col("gf").desc(),F.col("team")]
group_standings=sdf.withColumn("rank",F.row_number().over(Window.partitionBy("group_id").orderBy(*order)))
group_standings.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("group_standings")

group_final={g:(played_in_group[g]==6) for g in group_teams}
all_final=all(group_final.values())
thirds_df=group_standings.filter(F.col("rank")==3)
ovw=Window.orderBy(F.col("points").desc(),F.col("gd").desc(),F.col("gf").desc(),F.col("team"))
third_place_ranking=(thirds_df.withColumn("overall_rank",F.row_number().over(ovw))
    .withColumn("qualified",F.when(F.lit(all_final),F.col("overall_rank")<=8).otherwise(F.lit(False))))
third_place_ranking.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("third_place_ranking")


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ---- Knockout bracket + POTENTIAL OPPONENTS, from FIFA placeholders ---------
ko=[m for m in MATCHES if STAGE_ROUND.get(first_desc(m.get("StageName"))) not in (None,"GROUP")]
by_no={int(m["MatchNumber"]):m for m in ko}

def parse_group_ph(ph):
    """'1A'/'2B'/'3ABCDF' -> (pos, [groups]) or None"""
    if ph and ph[0] in "123" and all(c.isalpha() for c in ph[1:]) and len(ph)>=2:
        return int(ph[0]), list(ph[1:])
    return None

# ---- Current-standings snapshot -> UNIQUE R32 entrants -> team_list -----------
# team_list(x) reflects the CURRENT group_standings (req 2) and every team appears
# at most once across the 32 R32 slots (req 1): one team per qualifying position.
gs=[r.asDict() for r in group_standings.collect()]
by_grp={}
for r in gs: by_grp.setdefault(r['group_id'],[]).append(r)
for g in by_grp: by_grp[g].sort(key=lambda r:r['rank'])
cur={(g,p):by_grp[g][p-1]['team'] for g in by_grp for p in (1,2,3) if len(by_grp[g])>=p}
tpr=sorted([r.asDict() for r in third_place_ranking.collect()],key=lambda r:r['overall_rank'])
top_thirds=[r['team'] for r in tpr[:8]]
third_grp={r['team']:r['group_id'] for r in tpr}

def is_r32(m): return STAGE_ROUND.get(first_desc(m.get("StageName")))=="R32"
assigned=set(); slot_team={}
for no in sorted(by_no):                       # pass 1: FIFA-confirmed teams reserve their R32 slot
    m=by_no[no]
    if not is_r32(m): continue
    for idx,side in ((1,"Home"),(2,"Away")):
        nm=team_name(m.get(side))
        if nm: slot_team[(no,idx)]=nm; assigned.add(nm)
for no in sorted(by_no):                       # pass 2: fill unconfirmed slots from current standings
    m=by_no[no]
    if not is_r32(m): continue
    for idx,ph_key in ((1,"PlaceHolderA"),(2,"PlaceHolderB")):
        if (no,idx) in slot_team: continue
        pg=parse_group_ph(m.get(ph_key)); t=None
        if pg:
            pos,grps=pg
            if pos in (1,2) and len(grps)==1: t=cur.get((grps[0],pos))
            elif pos==3:
                for cand in top_thirds:
                    if cand not in assigned and third_grp.get(cand) in grps: t=cand; break
        if t and t not in assigned: slot_team[(no,idx)]=t; assigned.add(t)

memo={}
def occupants(no):                             # snapshot teams that can reach match `no`
    if no in memo: return memo[no]
    memo[no]=[]; m=by_no.get(no); out=[]
    if m:
        if is_r32(m):
            for idx in (1,2):
                t=slot_team.get((no,idx))
                if t: out.append(t)
        else:
            for ph_key in ("PlaceHolderA","PlaceHolderB"):
                mm=re.fullmatch(r"(?:W|RU)(\d+)",m.get(ph_key) or "")
                if mm: out+=occupants(int(mm.group(1)))
    seen=[]
    for t in out:
        if t and t not in seen: seen.append(t)
    memo[no]=seen; return seen

def side_list(no,idx,ph,confirmed):            # team_list candidates for one slot
    if confirmed: return []                    # confirmed slot: shown as confirmed, not in list (req 1)
    if is_r32(by_no[no]):
        t=slot_team.get((no,idx)); return [t] if t else []
    mm=re.fullmatch(r"(?:W|RU)(\d+)",ph or "")
    return occupants(int(mm.group(1))) if mm else []

rows=[]
for no in sorted(by_no):
    m=by_no[no]
    rnd=STAGE_ROUND.get(first_desc(m.get("StageName")))
    pa,pb=m.get("PlaceHolderA"),m.get("PlaceHolderB")
    t1,t2=team_name(m.get("Home")),team_name(m.get("Away"))
    p1=side_list(no,1,pa,t1)
    p2=side_list(no,2,pb,t2)
    played=m.get("MatchStatus")==0
    hs=m.get("HomeTeamScore") if played else None
    as_=m.get("AwayTeamScore") if played else None
    wnr=lsr=None
    if played:
        wid=m.get("Winner")
        if wid is not None and id_to_name.get(wid):
            wnr=id_to_name.get(wid)
        elif hs is not None and as_ is not None:
            wnr=t1 if hs>as_ else (t2 if as_>hs else None)
        if wnr and t1 and t2: lsr=t2 if wnr==t1 else t1
    # confirmed_team(x) = the team actually placed in this specific bracket game
    # (resolved by FIFA), else None. team_list(x) = full set of candidates.
    rows.append((no,rnd,pa,pb,t1,t2,t1,t2,
                 ", ".join([x for x in p1 if x]),", ".join([x for x in p2 if x]),
                 hs,as_,wnr,lsr,"PLAYED" if played else "SCHEDULED"))

bracket_match=spark.createDataFrame(rows,T.StructType([
    T.StructField("match_no",T.IntegerType()),T.StructField("round",T.StringType()),
    T.StructField("slot1_desc",T.StringType()),T.StructField("slot2_desc",T.StringType()),
    T.StructField("team1",T.StringType()),T.StructField("team2",T.StringType()),
    T.StructField("confirmed_team1",T.StringType()),T.StructField("confirmed_team2",T.StringType()),
    T.StructField("team_list1",T.StringType()),T.StructField("team_list2",T.StringType()),
    T.StructField("score1",T.IntegerType()),T.StructField("score2",T.IntegerType()),
    T.StructField("winner",T.StringType()),T.StructField("loser",T.StringType()),
    T.StructField("status",T.StringType())]))
bracket_match.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("bracket_match")


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

dim_group.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("dim_group")
dim_team.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("dim_team")

gp=fact_group_match.filter(F.col("status")=="PLAYED").count()
kp=bracket_match.filter(F.col("status")=="PLAYED").count()
champ=[r['winner'] for r in bracket_match.filter(F.col("match_no")==104).collect()]
print(f"Source=FIFA single-feed  group_played={gp}/72  knockout_played={kp}/32  all_groups_final={all_final}")
print("Champion:", champ[0] if champ and champ[0] else None)
for t in ["dim_group","dim_team","fact_group_match","fact_schedule","group_standings","third_place_ranking","bracket_match"]:
    print(t, spark.table(t).count())


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

