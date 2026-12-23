/* -*-  Mode: C++; c-file-style: "gnu"; indent-tabs-mode:nil; -*- */
/*
 * Multi-cell small-cell environment for multi-agent reinforcement learning (ns-3, connected to Python by ns3-gym).
 * Five small cells (by default) serve static users; every 0.1 s each cell's agent picks a sleep level and, with
 * --action=swlb, a load-balancing offset. The simulator computes the traffic, the radio links, the association of the
 * users, the queues, the power and the rewards, and returns them to Python.
 *
 * ACTIONS
 *   --action=sw (sleep-wake only): 4 values per cell, the sleep level (tier) 0 = Active, 1 = SM1, 2 = SM2, 3 = SM3.
 *   --action=swlb (sleep-wake with load balancing): a joint action per cell = sleep level (4) x offset (3) = 12 values,
 *   a = tier + 4 x k, offset = (k - 1) x --offsetDb (k = 0, 1, 2: -6, 0, +6 dB with offsetDb 6). The offset is a cell
 *   individual offset (CIO) on the association score: the cell's score (rate x free share) is multiplied by
 *   g_c = 10^(offset_c / 10) wherever the cell appears, as the serving cell (U_stay) and as a target (U_move, also for
 *   forced moves), like LTE's CIO in the A3 condition (Mn + Ocn > Mp + Ocp + Hys); a sleeping cell (SM3) is never a
 *   target. The observation includes the cell's own offset (one-hot, values 11-13 of 14 per cell). Offset changes have
 *   no switching cost; they are logged (off, offSw). With --action=sw every offset stays 0 dB (g = 1).
 *
 * LAYOUT AND USERS
 *   nCells small cells on a square grid, inter-site distance isd (150 m), antenna height 10 m, tx power 30 dBm.
 *   nUe static UEs, dropped uniformly at random over the grid area (+-isd/2 around the outer cells), 1.5 m high.
 *   Each UE belongs to the "area" of its geometrically nearest cell (fixed; used for its demand and for the
 *   per-area SINR measures, also when that cell sleeps).
 * TRAFFIC
 *   One load random walk per area (start 0.5, +-0.05 per step, clipped to [0, 1]), seeded per episode.
 *   HOTSPOTS (--hotspotsMax > 0): at the start of each episode, h ~ uniform{1..hotspotsMax} distinct areas, drawn
 *   uniformly (own random stream, seeded per episode), get the raw factor hotFactor (1.5), the others 1. The factors
 *   are then divided by their mean over the UEs (sum_a n_a hot_a / nUe, n_a = UEs in area a), so a hot area has
 *   1.5 x the demand of the others and the total demand stays the same for the same area loads. The effective area
 *   load is load_a x hot_a (the observation shows it clipped to [0, 1], plus a 0/1 "own area is a hotspot" flag).
 *   UE demand per step = effective area load x 1/ueRef in units of C0, the nominal cell capacity per step
 *   (C0 = bandwidth x nominalEff x 0.1 s). ueRef (--ueRef; 0 = auto = nUe / nCells) makes a cell's offered load the
 *   same at every network size.
 * RADIO (3GPP TR 38.901, UMi street canyon, fc = 3.5 GHz)
 *   Path loss: LOS = PL1/PL2 with breakpoint d'BP = 4 h'BS h'UT fc / c; NLOS = max(LOS, 35.3 log10 d3D + 22.4 +
 *   21.3 log10 fc - 0.3 (hUT - 1.5)). Each link is LOS with the UMi probability
 *   P_LOS = 1 (d2D <= 18 m), else 18/d2D + exp(-d2D/36) (1 - 18/d2D), drawn once per episode (static UEs).
 *   Log-normal shadowing per link, sigma 4 dB (LOS) / 7.82 dB (NLOS), drawn once per episode. Minimum distance 10 m.
 *   Noise: -174 dBm/Hz + 10 log10(10 MHz) + 9 dB noise figure.
 *   Association with --mlb=0: each UE attaches to the strongest TRANSMITTING cell (tiers 0-2). A cell in deep
 *   sleep (tier 3) transmits nothing and serves no one, so its UEs move to neighbours.
 *   LOAD-AWARE ASSOCIATION (--mlb=1; done by the network each step, not an agent action). An A3-style rule
 *   (3GPP TS 38.331 event A3 with hysteresis and a minimum stay) with a load-aware metric, as in mobility load
 *   balancing (cell individual offsets) and load-aware user association:
 *     rate_uc = service rate of c's tier x min(effCap, log2(1 + SINR_uc)), SINR_uc as below with c as the server;
 *     capEst_c = service rate of c's tier x (c's mean UE efficiency in the previous step, or nominalEff if it had
 *               no UEs) / nominalEff;  offered_c = this step's demand of the UEs currently attached to c;
 *     free_c(x) = max(mlbFreeFloor (0.05), 1 - (offered_c + x) / capEst_c);
 *     U_stay = rate_us x free_s(0) (s already carries u's demand d_u);  U_move(n) = rate_un x free_n(d_u).
 *   (1) Start of the episode: the strongest transmitting cell. (2) Forced: a UE whose cell is in SM3 (or that had no
 *   cell) moves to the transmitting cell with the largest U_move among those with SINR_un >= the association floor
 *   (--assocSinrDb; all transmitting cells if none qualifies); UEs in index order, offered loads updated after each.
 *   (3) Load balancing: a UE that has stayed >= mlbDwell (3) steps since its last move is a candidate if its best
 *   neighbour n (largest U_move among the transmitting cells with SINR_un >= the floor) gives
 *   U_move(n) > (1 + mlbMargin) U_stay; candidates are taken in decreasing order of U_move / U_stay, each re-checked
 *   with the offered loads updated by the moves already made (so a lightly loaded cell is not flooded in one step),
 *   then moved. Every move restarts the UE's stay counter. No random numbers are used.
 *   SINR_u = S_serving / (sum over the other transmitting cells j of rho_j S_j + N), where rho_j = cell j's
 *   resource use in the previous step (served / capacity, in [0, 1]; 0.5 at the start).
 *   UE spectral efficiency = min(5.5, log2(1 + SINR)) b/s/Hz (Shannon with a cap).
 * PER CELL, PER STEP (units of C0)
 *   capacity = service rate of its tier (1.0 / 0.85 / 0.40 / 0) x mean spectral efficiency of its UEs /
 *   nominalEff (resources shared equally among its UEs); arrivals = sum of its UEs' demand;
 *   served = min(buffer + arrivals, capacity); dropped = max(0, buffer + arrivals - capacity - 1);
 *   buffer = clamp(buffer + arrivals - served, 0, 1) (the buffer holds one C0).
 *   UEs with no transmitting cell at all are not served: their demand counts as dropped, in their area's cell.
 *   power: Active 0.6 + 0.4 x min(1, arrivals); SM1 0.5; SM2 0.15; SM3 0.01.
 * REWARD (weights from the command line, recorded by the Python side in run_meta.json)
 *   cost_c = wP power + 0.5 buffer + 0.1 switch + 1.0 overflow (buffer > 0.9) + wD x dropped_c
 *            + wS x share of the UEs in cell c's AREA whose SINR is below sinrThresholdDb (unserved UEs count);
 *   own reward r_c = -cost_c;  team reward = mean_c r_c - wLb x (1 - Jain index J of the awake cells), where J is on
 *   the awake cells' arrivals (--jainOn=arr) or on their utilisation = served / capacity (= rho, in [0, 1];
 *   0 for an awake cell with no UEs) (--jainOn=util). Both are logged (jainArr, jainUtil).
 *   AREA reward rA_c: the same terms, but the buffer and dropped traffic are cell c's AREA's share of every
 *   serving queue (area a's share of cell j = a's UEs' demand served by j / j's arrivals), plus the demand of a's
 *   UEs with no transmitting cell; power, switch and overflow stay cell c's own:
 *   rA_c = -(wP power_c + 0.5 areaBuffer_c + 0.1 switch_c + 1.0 overflow_c + wD areaDropped_c + wS lowShare_c).
 *   SHARED reward rS_c (used by "acting alone"): as rA, but each serving cell's power and overflow are also shared
 *   among the areas it serves, by the same served-demand share (a cell that serves no demand keeps its own power
 *   and overflow):
 *   rS_c = -(wP sharedPower_c + 0.5 areaBuffer_c + 0.1 switch_c + 1.0 sharedOverflow_c + wD areaDropped_c + wS lowShare_c).
 *   --rewardScale multiplies every cost term (default 1.0). The positive reward of the final runs is applied on the
 *   Python side (stage2/multicell_env.py).
 * NS3-GYM
 *   One step every 0.1 s. Action: one value per cell (see ACTIONS).
 *   Observation: 14 values per cell: [area load, buffer, tier one-hot (4), area mean SINR (dB + 10) / 40 clipped to
 *   [0, 1], served UEs / (2 x ueRef) clipped to [0, 1], own area is a hotspot (0/1), mean area load of the k = 2
 *   nearest cells, awake share of the k nearest cells, own offset one-hot (3)]. Python (multicell_env.py) picks the
 *   inputs of each version: own values (+ offset with --action=swlb) for "acting alone", plus the two neighbour
 *   values for "coordinated" (14 inputs with load balancing).
 *   Reward = the team reward; extra info carries every per-cell and network measure of the step (util, hot,
 *   re-associations into / out of each cell (hoIn / hoOut) and per step (moves; movesLb = load-balancing moves,
 *   the rest are forced or first attachments), jainArr, jainUtil, and per UE: assoc (serving cell, -1 none), lbUe
 *   (the UEs moved by load balancing in this step) and lbFrom (the cells they left).
 * LAYOUT LOG
 *   --layoutFile=<csv> (logging only, empty = off) writes the cells, the UEs (position, area, serving cell after the
 *   first step) and the hotspot areas of the episode; it changes no result.
 */

#include "ns3/core-module.h"
#include "ns3/opengym-module.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("MulticellSim");

static uint32_t nCells = 5, nUe = 90, stepCount = 0, kNbr = 2;
static double isd = 150.0, fcGhz = 3.5, bandwidthHz = 10e6, txDbm = 30.0, noiseFigureDb = 9.0;
static double nominalEff = 3.0, effCap = 5.5, ueRef = 0.0, sinrThresholdDb = -6.0;   // nominalEff, ueRef: command line
static double wD = 1.0, wS = 1.0, wLb = 0.5, wP = 0.5;   // reward weights (defaults; the runs pass their values)
static double rewardScale = 1.0;   // multiplies every cost term and so every reward (1.0 = unchanged)
static double assocSinrDb = std::numeric_limits<double>::quiet_NaN();   // SINR floor of the association targets; unset = sinrThresholdDb
static double netLowM6 = 0.0;   // logging only: share of UEs below -6 dB (unserved count), whatever sinrThresholdDb is
static const double serviceRate[4] = {1.0, 0.85, 0.40, 0.0};
static const double hBs = 10.0, hUt = 1.5;

static std::vector<double> cx, cy, areaLoad, buffer, rho;
static std::vector<uint32_t> ueArea, tier, prevTier;
static std::vector<std::vector<double>> rxDbm;      // [ue][cell] received power, dBm
static std::vector<std::vector<uint32_t>> nbrs;     // k nearest cells of each cell
static Ptr<UniformRandomVariable> walk;
static double noiseMw = 0.0;

// results of the last step (kept for the observation and the extra info)
static std::vector<double> cArr, cServed, cDropped, cPower, cUes, cSinrMean, cSinr5, aSinrMean, aLow, cReward, cSwitch;
static std::vector<double> cEff, cCap, aBuf, aDrop, aReward;   // area reward terms
static std::vector<double> aPow, aOver, sReward;              // shared reward terms
static double teamReward = 0.0, jain = 1.0, netSinrMean = 0.0, netSinr5 = 0.0, netLowShare = 0.0, unservedDemand = 0.0;
// logging only: SINR band counts over ALL UEs (Excellent >= 20, Good 13-20, Fair 0-13,
// Poor < 0 dB, unserved) and the SINR mean over all UEs with an unserved UE counted at -10 dB
static std::vector<double> bandCount(5, 0.0);
static double sinrAllMean = 0.0, rhoTxMean = 0.0;   // rhoTx: mean interference weight rho of the transmitting cells

// load-aware association and hotspots (off by default)
static uint32_t mlb = 0, mlbDwell = 3, hotspotsMax = 0;
static double mlbMargin = 0.2, mlbFreeFloor = 0.05, hotFactor = 1.5;
static std::string jainOn = "arr";
static std::vector<int> assoc, lastMove;        // serving cell of each UE (-1: none); step of its last move
static std::vector<double> hot;                 // per-area demand factor (normalised)
static std::vector<uint32_t> isHot;              // per-area hotspot flag
static std::string layoutFile = "";             // logging only (empty = off); see LAYOUT LOG in main()
static std::vector<double> ueX, ueY;             // UE positions (kept for the layout log; no extra random draws)
static std::string actionMode = "sw";            // "sw" (sleep level only) or "swlb" (sleep level x offset)
static double offsetDb = 3.0;                    // offset step, dB
static std::vector<uint32_t> offIdx;             // per cell: 0, 1, 2 = -offsetDb, 0, +offsetDb
static double offSwitches = 0.0;                 // offset changes in the last step

static double
CioGain(uint32_t c)
{
    return offIdx[c] == 1 ? 1.0 : std::pow(10.0, (static_cast<double>(offIdx[c]) - 1.0) * offsetDb / 10.0);
}
static std::vector<uint32_t> lbUe, lbFrom;       // UEs moved by load balancing in the last step, and their old cell
static std::vector<double> cUtil, cHoIn, cHoOut;
static double movesTotal = 0.0, movesLb = 0.0, jainArr = 1.0, jainUtil = 1.0;

static double
EffLoad(uint32_t a)
{
    return areaLoad[a] * hot[a];
}

static double
JainOf(const std::vector<double>& x)
{
    double s = 0.0, s2 = 0.0;
    uint32_t awake = 0;
    for (uint32_t c = 0; c < nCells; ++c)
        if (tier[c] != 3)
        {
            s += x[c];
            s2 += x[c] * x[c];
            awake++;
        }
    return (awake > 0 && s2 > 0) ? (s * s) / (awake * s2) : 1.0;
}

static double
UmiPathLossDb(double d2d, bool los)
{
    d2d = std::max(10.0, d2d);
    double d3d = std::sqrt(d2d * d2d + (hBs - hUt) * (hBs - hUt));
    double dbp = 4.0 * (hBs - 1.0) * (hUt - 1.0) * fcGhz * 1e9 / 3e8;
    double pl1 = 32.4 + 21.0 * std::log10(d3d) + 20.0 * std::log10(fcGhz);
    double pll = d2d <= dbp ? pl1
                            : 32.4 + 40.0 * std::log10(d3d) + 20.0 * std::log10(fcGhz) -
                                  9.5 * std::log10(dbp * dbp + (hBs - hUt) * (hBs - hUt));
    if (los)
        return pll;
    double nlos = 35.3 * std::log10(d3d) + 22.4 + 21.3 * std::log10(fcGhz) - 0.3 * (hUt - 1.5);
    return std::max(pll, nlos);
}

static double
Percentile5(std::vector<double> v)
{
    if (v.empty())
        return -100.0;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(0.05 * (v.size() - 1))];
}

static void
Associate(std::vector<int>& serving)
{
    for (uint32_t u = 0; u < nUe; ++u)
    {   // strongest transmitting cell (with --mlb=1: the start of the episode)
        double best = -1e9;
        for (uint32_t c = 0; c < nCells; ++c)
            if (tier[c] != 3 && rxDbm[u][c] > best)
            {
                best = rxDbm[u][c];
                serving[u] = static_cast<int>(c);
            }
    }
    if (!mlb || assoc.empty())
        return;
    // load-aware association (rule in the header)
    std::vector<std::vector<double>> rate(nUe, std::vector<double>(nCells, 0.0)), sinrUc(rate);
    for (uint32_t u = 0; u < nUe; ++u)
        for (uint32_t c = 0; c < nCells; ++c)
            if (tier[c] != 3)
            {
                double interf = noiseMw;
                for (uint32_t j = 0; j < nCells; ++j)
                    if (j != c && tier[j] != 3)
                        interf += rho[j] * std::pow(10.0, rxDbm[u][j] / 10.0);
                double sinr = std::pow(10.0, rxDbm[u][c] / 10.0) / interf;
                sinrUc[u][c] = 10.0 * std::log10(sinr);
                rate[u][c] = serviceRate[tier[c]] * std::min(effCap, std::log2(1.0 + sinr));
            }
    std::vector<double> capEst(nCells, 0.0), offered(nCells, 0.0), d(nUe, 0.0);
    for (uint32_t c = 0; c < nCells; ++c)
        if (tier[c] != 3)
            capEst[c] = serviceRate[tier[c]] * (cEff[c] > 0 ? cEff[c] : nominalEff) / nominalEff;
    auto freeShare = [&](uint32_t c, double x) {
        return std::max(mlbFreeFloor, 1.0 - (offered[c] + x) / capEst[c]);
    };
    // best transmitting cell other than s by U_move, among those with SINR >= the threshold; forced moves fall back
    // to all transmitting cells when none qualifies. The threshold is --assocSinrDb (unset = --sinrThresholdDb).
    const double assocThr = std::isnan(assocSinrDb) ? sinrThresholdDb : assocSinrDb;
    auto bestTarget = [&](uint32_t u, int s, bool isForced, double& uBest) {
        int n = -1;
        for (int pass = 0; pass < (isForced ? 2 : 1) && n < 0; ++pass)
            for (uint32_t c = 0; c < nCells; ++c)
                if (tier[c] != 3 && static_cast<int>(c) != s && (pass == 1 || sinrUc[u][c] >= assocThr))
                {
                    double v = rate[u][c] * freeShare(c, d[u]) * CioGain(c);
                    if (n < 0 || v > uBest)
                    {
                        uBest = v;
                        n = static_cast<int>(c);
                    }
                }
        return n;
    };
    int now = static_cast<int>(stepCount);
    std::vector<bool> forced(nUe, false);
    for (uint32_t u = 0; u < nUe; ++u)
    {
        d[u] = EffLoad(ueArea[u]) / ueRef;
        serving[u] = assoc[u];
        if (assoc[u] >= 0 && tier[assoc[u]] != 3)
            offered[assoc[u]] += d[u];
        else
            forced[u] = true;
    }
    for (uint32_t u = 0; u < nUe; ++u)
        if (forced[u])
        {
            serving[u] = -1;
            double v = 0.0;
            int n = bestTarget(u, -1, true, v);
            if (n < 0)
                continue;
            serving[u] = n;
            offered[n] += d[u];
            lastMove[u] = now;
        }
    std::vector<std::pair<double, uint32_t>> cands;
    for (uint32_t u = 0; u < nUe; ++u)
    {
        if (forced[u] || serving[u] < 0 || now - lastMove[u] < static_cast<int>(mlbDwell))
            continue;
        double un = 0.0;
        int s = serving[u];
        double us = rate[u][s] * freeShare(s, 0.0) * CioGain(s);
        int n = bestTarget(u, s, false, un);
        if (n >= 0 && un > (1.0 + mlbMargin) * us)
            cands.push_back({-un / us, u});
    }
    std::sort(cands.begin(), cands.end());   // largest gain first; ties: lower UE index
    for (const auto& cand : cands)
    {
        uint32_t u = cand.second;
        int s = serving[u];
        double un = 0.0, us = rate[u][s] * freeShare(s, 0.0) * CioGain(s);
        int n = bestTarget(u, s, false, un);
        if (n < 0 || un <= (1.0 + mlbMargin) * us)
            continue;
        offered[s] -= d[u];
        offered[n] += d[u];
        serving[u] = n;
        lastMove[u] = now;
        movesLb += 1.0;
        lbUe.push_back(u);
        lbFrom.push_back(static_cast<uint32_t>(s));
    }
}

static void
StepEnvironment()
{
    std::vector<int> serving(nUe, -1);
    std::vector<double> sinrDb(nUe, -100.0), eff(nUe, 0.0);
    {   // logging only: the rho the SINR below uses (the previous step's utilisation), mean over transmitting cells
        double sr = 0.0, nr = 0.0;
        for (uint32_t c = 0; c < nCells; ++c)
            if (tier[c] != 3)
            {
                sr += rho[c];
                nr += 1.0;
            }
        rhoTxMean = nr > 0 ? sr / nr : 0.0;
    }
    movesTotal = movesLb = 0.0;
    lbUe.clear();
    lbFrom.clear();
    Associate(serving);
    cHoIn.assign(nCells, 0.0);
    cHoOut.assign(nCells, 0.0);
    if (!assoc.empty())
        for (uint32_t u = 0; u < nUe; ++u)
            if (serving[u] != assoc[u])
            {
                movesTotal += 1.0;
                if (assoc[u] >= 0)
                    cHoOut[assoc[u]] += 1.0;
                if (serving[u] >= 0)
                    cHoIn[serving[u]] += 1.0;
            }
    assoc = serving;
    for (uint32_t u = 0; u < nUe; ++u)
    {
        if (serving[u] < 0)
            continue;
        double best = rxDbm[u][serving[u]];
        double interf = noiseMw;
        for (uint32_t c = 0; c < nCells; ++c)
            if (static_cast<int>(c) != serving[u] && tier[c] != 3)
                interf += rho[c] * std::pow(10.0, rxDbm[u][c] / 10.0);
        double sinr = std::pow(10.0, best / 10.0) / interf;
        sinrDb[u] = 10.0 * std::log10(sinr);
        eff[u] = std::min(effCap, std::log2(1.0 + sinr));
    }
    cArr.assign(nCells, 0.0);
    cUes.assign(nCells, 0.0);
    std::vector<double> effSum(nCells, 0.0), unservedArea(nCells, 0.0);
    std::vector<std::vector<double>> cellSinr(nCells), areaSinr(nCells);
    std::vector<double> areaN(nCells, 0.0), areaLowN(nCells, 0.0), allSinr;
    std::vector<std::vector<double>> areaArr(nCells, std::vector<double>(nCells, 0.0));   // [area][serving cell]
    double demandTotal = 0.0;
    uint32_t lowTotal = 0, lowM6Total = 0;
    unservedDemand = 0.0;
    for (uint32_t u = 0; u < nUe; ++u)
    {
        double demand = EffLoad(ueArea[u]) / ueRef;
        demandTotal += demand;
        areaN[ueArea[u]] += 1.0;
        bool low = sinrDb[u] < sinrThresholdDb;
        areaLowN[ueArea[u]] += low ? 1.0 : 0.0;
        lowTotal += low ? 1 : 0;
        lowM6Total += sinrDb[u] < -6.0 ? 1 : 0;
        if (serving[u] < 0)
        {
            unservedArea[ueArea[u]] += demand;
            unservedDemand += demand;
            continue;
        }
        uint32_t c = static_cast<uint32_t>(serving[u]);
        areaArr[ueArea[u]][c] += demand;
        cArr[c] += demand;
        cUes[c] += 1.0;
        effSum[c] += eff[u];
        cellSinr[c].push_back(sinrDb[u]);
        areaSinr[ueArea[u]].push_back(sinrDb[u]);
        allSinr.push_back(sinrDb[u]);
    }
    cServed.assign(nCells, 0.0);
    cDropped.assign(nCells, 0.0);
    cPower.assign(nCells, 0.0);
    cSinrMean.assign(nCells, -100.0);
    cSinr5.assign(nCells, -100.0);
    aSinrMean.assign(nCells, -100.0);
    aLow.assign(nCells, 0.0);
    cReward.assign(nCells, 0.0);
    cSwitch.assign(nCells, 0.0);
    cEff.assign(nCells, 0.0);
    cCap.assign(nCells, 0.0);
    std::vector<double> queueDrop(nCells, 0.0);
    double rewardSum = 0.0;
    for (uint32_t c = 0; c < nCells; ++c)
    {
        cEff[c] = cUes[c] > 0 ? effSum[c] / cUes[c] : 0.0;
        double cap = cUes[c] > 0 ? serviceRate[tier[c]] * cEff[c] / nominalEff : 0.0;
        cCap[c] = cap;
        double queue = buffer[c] + cArr[c];
        cServed[c] = std::min(queue, cap);
        queueDrop[c] = std::max(0.0, queue - cap - 1.0);
        cDropped[c] = queueDrop[c] + unservedArea[c];
        buffer[c] = std::max(0.0, std::min(1.0, queue - cServed[c]));
        rho[c] = cap > 0 ? std::min(1.0, cServed[c] / cap) : 0.0;
        cPower[c] = tier[c] == 0 ? 0.6 + 0.4 * std::min(1.0, cArr[c]) : (tier[c] == 1 ? 0.5 : (tier[c] == 2 ? 0.15 : 0.01));
        if (!cellSinr[c].empty())
        {
            cSinrMean[c] = std::accumulate(cellSinr[c].begin(), cellSinr[c].end(), 0.0) / cellSinr[c].size();
            cSinr5[c] = Percentile5(cellSinr[c]);
        }
        if (!areaSinr[c].empty())
            aSinrMean[c] = std::accumulate(areaSinr[c].begin(), areaSinr[c].end(), 0.0) / areaSinr[c].size();
        aLow[c] = areaN[c] > 0 ? areaLowN[c] / areaN[c] : 0.0;
        cSwitch[c] = tier[c] != prevTier[c] ? 1.0 : 0.0;
        double overflow = buffer[c] > 0.9 ? 1.0 : 0.0;
        double cost = wP * cPower[c] + 0.5 * buffer[c] + 0.1 * cSwitch[c] + 1.0 * overflow + wD * cDropped[c] +
                      wS * aLow[c];
        cReward[c] = -rewardScale * cost;
        rewardSum += cReward[c];
    }
    // the area reward (each area's share of every serving queue)
    aBuf.assign(nCells, 0.0);
    aDrop.assign(nCells, 0.0);
    aReward.assign(nCells, 0.0);
    aPow.assign(nCells, 0.0);
    aOver.assign(nCells, 0.0);
    sReward.assign(nCells, 0.0);
    for (uint32_t c = 0; c < nCells; ++c)
        if (cArr[c] <= 0)
        {   // serves no demand: keeps its own power and overflow
            aPow[c] += cPower[c];
            aOver[c] += buffer[c] > 0.9 ? 1.0 : 0.0;
        }
    for (uint32_t a = 0; a < nCells; ++a)
    {
        for (uint32_t c = 0; c < nCells; ++c)
            if (cArr[c] > 0 && areaArr[a][c] > 0)
            {
                double share = areaArr[a][c] / cArr[c];
                aBuf[a] += share * buffer[c];
                aDrop[a] += share * queueDrop[c];
                aPow[a] += share * cPower[c];
                aOver[a] += share * (buffer[c] > 0.9 ? 1.0 : 0.0);
            }
        aDrop[a] += unservedArea[a];
        double overflow = buffer[a] > 0.9 ? 1.0 : 0.0;
        aReward[a] = -rewardScale * (wP * cPower[a] + 0.5 * aBuf[a] + 0.1 * cSwitch[a] + 1.0 * overflow + wD * aDrop[a] + wS * aLow[a]);
    }
    for (uint32_t a = 0; a < nCells; ++a)
        sReward[a] = -rewardScale * (wP * aPow[a] + 0.5 * aBuf[a] + 0.1 * cSwitch[a] + 1.0 * aOver[a] + wD * aDrop[a] + wS * aLow[a]);
    cUtil.assign(nCells, 0.0);
    for (uint32_t c = 0; c < nCells; ++c)
        cUtil[c] = tier[c] != 3 ? rho[c] : 0.0;   // served / capacity (0 with no UEs)
    jainArr = JainOf(cArr);
    jainUtil = JainOf(cUtil);
    jain = jainOn == "util" ? jainUtil : jainArr;
    teamReward = rewardSum / nCells - rewardScale * wLb * (1.0 - jain);
    netSinrMean = allSinr.empty() ? -100.0 : std::accumulate(allSinr.begin(), allSinr.end(), 0.0) / allSinr.size();
    netSinr5 = Percentile5(allSinr);
    netLowShare = static_cast<double>(lowTotal) / nUe;
    netLowM6 = static_cast<double>(lowM6Total) / nUe;
    bandCount.assign(5, 0.0);
    double sumAll = 0.0;
    for (uint32_t u = 0; u < nUe; ++u)
    {
        double v = serving[u] < 0 ? -10.0 : sinrDb[u];
        sumAll += v;
        bandCount[serving[u] < 0 ? 4 : (v >= 20.0 ? 0 : (v >= 13.0 ? 1 : (v >= 0.0 ? 2 : 3)))] += 1.0;
    }
    sinrAllMean = sumAll / nUe;
    (void)demandTotal;
}

Ptr<OpenGymSpace>
MyGetObservationSpace()
{
    std::vector<uint32_t> shape = {nCells * 14};
    return CreateObject<OpenGymBoxSpace>(0.0, 1.0, shape, TypeNameGet<float>());
}

Ptr<OpenGymSpace>
MyGetActionSpace()
{
    std::vector<uint32_t> shape = {nCells};
    return CreateObject<OpenGymBoxSpace>(0.0, actionMode == "swlb" ? 11.0 : 3.0, shape, TypeNameGet<float>());
}

bool MyGetGameOver() { return false; }
float MyGetReward() { return static_cast<float>(teamReward); }

Ptr<OpenGymDataContainer>
MyGetObservation()
{
    std::vector<uint32_t> shape = {nCells * 14};
    Ptr<OpenGymBoxContainer<float>> box = CreateObject<OpenGymBoxContainer<float>>(shape);
    for (uint32_t c = 0; c < nCells; ++c)
    {
        box->AddValue(std::min(1.0, EffLoad(c)));
        box->AddValue(buffer[c]);
        for (uint32_t t = 0; t < 4; ++t)
            box->AddValue(tier[c] == t ? 1.0f : 0.0f);
        box->AddValue(std::max(0.0, std::min(1.0, (aSinrMean[c] + 10.0) / 40.0)));
        box->AddValue(std::min(1.0, cUes[c] / (2.0 * ueRef)));
        box->AddValue(isHot[c] ? 1.0f : 0.0f);
        double nl = 0.0, na = 0.0;
        for (uint32_t j : nbrs[c])
        {
            nl += std::min(1.0, EffLoad(j));
            na += tier[j] != 3 ? 1.0 : 0.0;
        }
        box->AddValue(nl / nbrs[c].size());
        box->AddValue(na / nbrs[c].size());
        for (uint32_t k = 0; k < 3; ++k)   // own offset, one-hot (always 0 dB with --action=sw)
            box->AddValue(offIdx[c] == k ? 1.0f : 0.0f);
    }
    return box;
}

static std::string
Join(const std::vector<double>& v)
{
    std::ostringstream o;
    o << std::setprecision(6);
    for (std::size_t i = 0; i < v.size(); ++i)
        o << (i ? "," : "") << v[i];
    return o.str();
}

std::string
MyGetExtraInfo()
{
    std::vector<double> t(tier.begin(), tier.end());
    std::ostringstream oss;
    oss << std::setprecision(6) << "step=" << stepCount << ";team=" << teamReward << ";jain=" << jain
        << ";sinrMean=" << netSinrMean << ";sinrP5=" << netSinr5 << ";lowShare=" << netLowShare
        << ";unserved=" << unservedDemand << ";r=" << Join(cReward) << ";tier=" << Join(t)
        << ";switch=" << Join(cSwitch) << ";load=" << Join(areaLoad) << ";arr=" << Join(cArr)
        << ";served=" << Join(cServed) << ";dropped=" << Join(cDropped) << ";buffer=" << Join(buffer)
        << ";power=" << Join(cPower) << ";ues=" << Join(cUes) << ";cSinr=" << Join(cSinrMean)
        << ";cSinr5=" << Join(cSinr5) << ";aSinr=" << Join(aSinrMean) << ";aLow=" << Join(aLow)
        << ";rA=" << Join(aReward) << ";rS=" << Join(sReward) << ";aPow=" << Join(aPow) << ";aBuf=" << Join(aBuf) << ";aDrop=" << Join(aDrop) << ";eff=" << Join(cEff)
        << ";cap=" << Join(cCap) << ";util=" << Join(cUtil) << ";hot=" << Join(hot) << ";hoIn=" << Join(cHoIn)
        << ";hoOut=" << Join(cHoOut) << ";moves=" << movesTotal << ";movesLb=" << movesLb << ";jainArr=" << jainArr
        << ";jainUtil=" << jainUtil;
    std::vector<double> as(assoc.begin(), assoc.end()), lb(lbUe.begin(), lbUe.end()), lf(lbFrom.begin(), lbFrom.end());
    oss << ";assoc=" << Join(as) << ";lbUe=" << Join(lb) << ";lbFrom=" << Join(lf);
    oss << ";bands=" << Join(bandCount) << ";sinrAll=" << sinrAllMean << ";rhoTx=" << rhoTxMean;
    std::vector<double> offDb(nCells);
    for (uint32_t c = 0; c < nCells; ++c)
        offDb[c] = (static_cast<double>(offIdx[c]) - 1.0) * offsetDb;
    oss << ";off=" << Join(offDb) << ";offSw=" << offSwitches << ";lowM6=" << netLowM6;
    return oss.str();
}

bool
MyExecuteActions(Ptr<OpenGymDataContainer> action)
{
    Ptr<OpenGymBoxContainer<float>> box = DynamicCast<OpenGymBoxContainer<float>>(action);
    if (!box)
        return false;
    std::vector<float> a = box->GetData();
    prevTier = tier;
    offSwitches = 0.0;
    for (uint32_t c = 0; c < nCells && c < a.size(); ++c)
    {
        uint32_t v = static_cast<uint32_t>(std::lround(std::min(actionMode == "swlb" ? 11.0f : 3.0f, std::max(0.0f, a[c]))));
        tier[c] = v % 4;
        uint32_t k = actionMode == "swlb" ? v / 4 : 1;
        offSwitches += k != offIdx[c] ? 1.0 : 0.0;
        offIdx[c] = k;
    }
    for (auto& l : areaLoad)
        l = std::max(0.0, std::min(1.0, l + walk->GetValue(-0.05, 0.05)));
    StepEnvironment();
    stepCount++;
    return true;
}

void
ScheduleNextStateRead(double envStepTime, Ptr<OpenGymInterface> openGym)
{
    Simulator::Schedule(Seconds(envStepTime), &ScheduleNextStateRead, envStepTime, openGym);
    openGym->NotifyCurrentState();
}

int
main(int argc, char* argv[])
{
    uint32_t simSeed = 1, openGymPort = 5555, steps = 200;
    double envStepTime = 0.1;
    CommandLine cmd;
    cmd.AddValue("openGymPort", "OpenGym port", openGymPort);
    cmd.AddValue("simSeed", "ns-3 run number (per-episode sim seed)", simSeed);
    cmd.AddValue("nCells", "number of small cells", nCells);
    cmd.AddValue("nUe", "number of UEs", nUe);
    cmd.AddValue("steps", "decision steps per episode", steps);
    cmd.AddValue("isd", "inter-site distance, m", isd);
    cmd.AddValue("wD", "reward weight of dropped traffic", wD);
    cmd.AddValue("wS", "reward weight of the area's share of UEs below the SINR threshold", wS);
    cmd.AddValue("wLb", "team-reward weight of (1 - Jain index of awake cells)", wLb);
    cmd.AddValue("sinrThresholdDb", "SINR outage threshold, dB", sinrThresholdDb);
    cmd.AddValue("wP", "reward weight of the power term", wP);
    cmd.AddValue("rewardScale", "multiplies every cost term (all rewards, team incl. the Jain term); 1.0 = unchanged", rewardScale);
    cmd.AddValue("assocSinrDb", "SINR floor of the association targets, dB (unset = sinrThresholdDb)", assocSinrDb);
    cmd.AddValue("nominalEff", "nominal spectral efficiency defining C0 (b/s/Hz)", nominalEff);
    cmd.AddValue("mlb", "1 = load-aware association by the network, 0 = strongest cell", mlb);
    cmd.AddValue("mlbMargin", "load-balancing move if U_move > (1 + margin) U_stay", mlbMargin);
    cmd.AddValue("mlbDwell", "minimum stay (steps) after a move before a load-balancing move", mlbDwell);
    cmd.AddValue("mlbFreeFloor", "floor of the free capacity share", mlbFreeFloor);
    cmd.AddValue("hotspotsMax", "hotspot areas per episode ~ uniform{1..max}; 0 = none", hotspotsMax);
    cmd.AddValue("hotFactor", "demand factor of a hotspot area", hotFactor);
    cmd.AddValue("action", "'sw' (sleep level, 4 actions) or 'swlb' (sleep level x offset, 12 actions)", actionMode);
    cmd.AddValue("offsetDb", "load-balancing offset step, dB (offsets -x, 0, +x)", offsetDb);
    cmd.AddValue("jainOn", "Jain index in the team reward on 'arr' (arrivals) or 'util' (utilisation)", jainOn);
    cmd.AddValue("layoutFile", "logging only: write the layout (cells, UEs, areas, hotspots, serving cell after the first step) to this CSV; empty = off", layoutFile);
    cmd.AddValue("ueRef", "UEs per cell that make a cell's offered load = area load (0 = auto: nUe / nCells)", ueRef);
    cmd.Parse(argc, argv);
    if (ueRef <= 0.0)
        ueRef = static_cast<double>(nUe) / nCells;
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(simSeed);
    noiseMw = std::pow(10.0, (-174.0 + 10.0 * std::log10(bandwidthHz) + noiseFigureDb) / 10.0);

    uint32_t cols = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(nCells))));
    uint32_t rows = (nCells + cols - 1) / cols;
    for (uint32_t i = 0; i < nCells; ++i)
    {
        cx.push_back((i % cols) * isd);
        cy.push_back((i / cols) * isd);
    }
    nbrs.assign(nCells, {});
    for (uint32_t c = 0; c < nCells; ++c)
    {
        std::vector<std::pair<double, uint32_t>> d;
        for (uint32_t j = 0; j < nCells; ++j)
            if (j != c)
                d.push_back({std::hypot(cx[c] - cx[j], cy[c] - cy[j]), j});
        std::sort(d.begin(), d.end());
        for (uint32_t k = 0; k < kNbr && k < d.size(); ++k)
            nbrs[c].push_back(d[k].second);
    }
    Ptr<UniformRandomVariable> pos = CreateObject<UniformRandomVariable>();
    Ptr<UniformRandomVariable> losDraw = CreateObject<UniformRandomVariable>();
    Ptr<NormalRandomVariable> shadow = CreateObject<NormalRandomVariable>();
    rxDbm.assign(nUe, std::vector<double>(nCells, 0.0));
    for (uint32_t u = 0; u < nUe; ++u)
    {
        double x = pos->GetValue(-isd / 2, (cols - 1) * isd + isd / 2);
        double y = pos->GetValue(-isd / 2, (rows - 1) * isd + isd / 2);
        ueX.push_back(x);
        ueY.push_back(y);
        uint32_t best = 0;
        double bestD = 1e18;
        for (uint32_t c = 0; c < nCells; ++c)
        {
            double d = std::hypot(x - cx[c], y - cy[c]);
            double pLos = d <= 18.0 ? 1.0 : 18.0 / d + std::exp(-d / 36.0) * (1.0 - 18.0 / d);
            bool los = losDraw->GetValue() < pLos;
            double sh = shadow->GetValue() * (los ? 4.0 : 7.82);
            rxDbm[u][c] = txDbm - UmiPathLossDb(d, los) + sh;
            if (d < bestD)
            {
                bestD = d;
                best = c;
            }
        }
        ueArea.push_back(best);
    }
    walk = CreateObject<UniformRandomVariable>();
    hot.assign(nCells, 1.0);
    isHot.assign(nCells, 0);
    offIdx.assign(nCells, 1);   // 0 dB
    if (hotspotsMax > 0)
    {   // created after the other streams, so the other draws do not depend on the hotspot option
        Ptr<UniformRandomVariable> hotDraw = CreateObject<UniformRandomVariable>();
        uint32_t h = hotDraw->GetInteger(1, std::min(hotspotsMax, nCells));
        std::vector<uint32_t> idx(nCells);
        std::iota(idx.begin(), idx.end(), 0);
        for (uint32_t i = 0; i < h; ++i)
        {
            std::swap(idx[i], idx[hotDraw->GetInteger(i, nCells - 1)]);
            hot[idx[i]] = hotFactor;
            isHot[idx[i]] = 1;
        }
        double w = 0.0;   // mean factor over the UEs -> 1 (the total demand is unchanged)
        for (uint32_t u = 0; u < nUe; ++u)
            w += hot[ueArea[u]] / nUe;
        for (auto& f : hot)
            f /= w;
    }
    lastMove.assign(nUe, -static_cast<int>(mlbDwell));
    areaLoad.assign(nCells, 0.5);
    buffer.assign(nCells, 0.0);
    rho.assign(nCells, 0.5);
    tier.assign(nCells, 0);
    prevTier.assign(nCells, 0);
    StepEnvironment(); // the state before the first decision (all Active)
    if (!layoutFile.empty())
    {   // LAYOUT LOG: logging only, no random draws, no state change
        std::ofstream f(layoutFile);
        f << "kind,id,x_m,y_m,area,is_hot,hot_factor,serving_first_step\n" << std::setprecision(10);
        for (uint32_t c = 0; c < nCells; ++c)
            f << "cell," << c << "," << cx[c] << "," << cy[c] << "," << c << "," << isHot[c] << "," << hot[c] << ",\n";
        for (uint32_t u = 0; u < nUe; ++u)
            f << "ue," << u << "," << ueX[u] << "," << ueY[u] << "," << ueArea[u] << "," << isHot[ueArea[u]] << "," << hot[ueArea[u]] << ","
              << assoc[u] << "\n";
    }

    Ptr<OpenGymInterface> openGym = CreateObject<OpenGymInterface>(openGymPort);
    openGym->SetGetActionSpaceCb(MakeCallback(&MyGetActionSpace));
    openGym->SetGetObservationSpaceCb(MakeCallback(&MyGetObservationSpace));
    openGym->SetGetGameOverCb(MakeCallback(&MyGetGameOver));
    openGym->SetGetObservationCb(MakeCallback(&MyGetObservation));
    openGym->SetGetRewardCb(MakeCallback(&MyGetReward));
    openGym->SetGetExtraInfoCb(MakeCallback(&MyGetExtraInfo));
    openGym->SetExecuteActionsCb(MakeCallback(&MyExecuteActions));
    Simulator::Schedule(Seconds(0.0), &ScheduleNextStateRead, envStepTime, openGym);
    Simulator::Stop(Seconds((steps + 1) * envStepTime));
    Simulator::Run();
    openGym->NotifySimulationEnd();
    Simulator::Destroy();
    return 0;
}
