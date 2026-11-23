###############################################################################
# Flowsheet Decomposition: Three ED Units in Series with Recycle  (V3, no CP)
#
# Description:
#   Same flowsheet and same unit physics as flowsheet3EDMolFlowV2NoCP.py
#   (no concentration polarization: Donnan, diffusion and osmosis use the bulk
#   average concentrations), written in the same style. The equations are
#   reformulated so BARON can relax them well:
#     - intermediate quantities are Vars with their own short constraints
#       (pyo.Expression gets copied into every constraint that uses it)
#     - inlet concentration: concIn * flowIn = molNIn  (no molN / flow division)
#     - inlet solute in component balances: flowInConc * concIn = flowSplit * molNIn / numCells
#     - outlet solute nOut = flowOut * concOut is a Var, so the linking
#       constraints (molNStream / molWStream) are linear
#     - Donnan in log form (no exp)
#     - current density and membrane area are Vars
#     - pumping cost: Re cancels in the concentrate term, see opex2 section
#     - no mutable Params (they crash the BAR writer in second-stage constraints)
#     - finite bounds on every variable (derived from the other bounds and the
#       model equations, so they cut nothing feasible)
#     - overall N and water balances (stream 2 + stream 7 = feed) in first stage
#
# BUG FIXED (changes the model):
#   In the V2 no-CP file memLength was never used: every area was
#   memWidth * memWidth and the pressure drop used memWidth as the channel
#   length. Here area = memLength * memWidth and the pressure drop uses memLength.
#   The pressure drop keeps the velocity (Darcy) form of the no-CP file:
#     presDrop = rho * f * L * u**2 / (4 * delta),  u = 0.5 * (Fout + Fin) / (W * delta)
#
# CHANGES THAT ALTER THE FEASIBLE SET (on purpose):
#   A. conConcUBStream*: the V2 version
#        molN*(rho - 40000*MW_N) - 40000*molW*MW_H2O <= 0
#      means conc <= 40000 mol/m3 (560,000 mg-N/L), not 40000 mg-N/L.
#      Here it is conc <= 40000 mg-N/L.
#   B. conPurityED1 / conPurityED3: V2 counted mg-N per kg of water, which is not the
#      concentration used everywhere else (mol per m3 of solution). At the V2 optimum the
#      product was 29,126 mg-N/L, not 30,000. Now exact, same linear form as the caps.
#   C. conAspectRatio: memWidth <= memLength. Without CP nothing penalizes wide, slow
#      channels, and V2 solutions sat at memWidth = 10 m with lengths of 1-35 cm.
#      An optional minimum-velocity constraint is included, commented out.
#   D. conTonsN: N recovered in the product (stream 7) over the plant life is fixed at
#      pm.tonsNTarget (500 t, as in 3ED_Flowsheet.py). With a total-cost objective and no
#      recovery target, recovery just sat wherever the stream 2 purity spec allowed.
#      $/ton-N = objective / tonsNTarget.
#
# SCALING (exact, does not change the model):
#   V2-style coefficients ranged from 1e-17 (opex2) to 1e6 (conc caps). BARON closed the
#   root gap on points that were not optimal (a cheaper feasible point existed), which
#   points at bound tightening on these constraints. Now:
#     - pumping costs are Vars in $ (opex2Conc, opex2Dil) and the channel thickness enters
#       the pumping constraints as (1000*thickness) in mm, so coefficients are O(0.1-10)
#     - conFluxIonsTotal / conFluxWaterTotal divided through by their scale factors
#     - first-stage concentration and purity constraints divided by rho
#
# Flowsheet Topology:
#   Feed (1) -> ED1 -> Stream 2 (dilute outlet / treated discharge)
#                    Stream 3 (concentrate) -> Mixer2 -> Stream 4 -> ED2
#   ED2 -> Stream 5 (concentrate) -> ED3 -> Stream 7 (concentrate product)
#   ED2 -> Stream 6 (dilute, recycle to Mixer1)
#   ED3 -> Stream 8 (dilute, recycle to Mixer2)
###############################################################################
from ...main import StoModelBuilder
import pyomo.environ as pyo
import numpy as np

###############################################################################
# Build the Flowsheet Model
###############################################################################

def const_model(returnPyomoModel: bool = False):

    pm = pyo.ConcreteModel()
    pm.units = pyo.Set(initialize=[1, 2, 3])

    # =========================================================================
    # PARAMETERS (none of them mutable)
    # =========================================================================

    pm.numCells          = pyo.Param(initialize=500)
    pm.daysOperation     = pyo.Param(initialize=7 * 365)
    pm.Rg                = pyo.Param(initialize=8.314)
    pm.temp              = pyo.Param(initialize=273.15 + 25)
    pm.faraday           = pyo.Param(initialize=96485.3321)
    pm.molweightN        = pyo.Param(initialize=14.0067)
    pm.molweightNH4Cl    = pyo.Param(initialize=53.491)
    pm.thicknessCEM      = pyo.Param(initialize=0.00011)
    pm.thicknessAEM      = pyo.Param(initialize=0.000105)
    pm.permSelCEM        = pyo.Param(initialize=0.9)
    pm.permSelAEM        = pyo.Param(initialize=0.9)
    pm.transCEM          = pyo.Param(initialize=0.95)
    pm.transAEM          = pyo.Param(initialize=0.95)
    pm.transIonConc      = pyo.Param(initialize=0.491)
    pm.transIonDil       = pyo.Param(initialize=0.509)
    pm.saltDiffCEM       = pyo.Param(initialize=1e-12)
    pm.saltDiffAEM       = pyo.Param(initialize=1e-12)
    pm.saltDiffConc      = pyo.Param(initialize=1.84e-9)
    pm.saltDiffDil       = pyo.Param(initialize=1.84e-9)
    pm.waterPermCEM      = pyo.Param(initialize=7.79e-11 / 3600)
    pm.waterPermAEM      = pyo.Param(initialize=6.29e-11 / 3600)
    pm.vantHoffNumber    = pyo.Param(initialize=2)
    pm.molweightH2O      = pyo.Param(initialize=0.018)   # kg/mol
    pm.molweightH2OgMol  = pyo.Param(initialize=18.01528)  # g/mol
    pm.densityH2O        = pyo.Param(initialize=1000)
    pm.densityH2OGM3     = pyo.Param(initialize = 1000 * 1000)   # g/m3
    pm.densityManure     = pyo.Param(initialize=1000)
    pm.viscosityManure   = pyo.Param(initialize=1e-3)
    pm.waterTransNumber  = pyo.Param(initialize=6 + 8 + 2)   # was mutable=True in V2
    pm.osmoticCoeff      = pyo.Param(initialize=1)
    pm.resBlank          = pyo.Param(initialize=2.5e-5)
    pm.resCEM            = pyo.Param(initialize=2.5e-4)
    pm.resAEM            = pyo.Param(initialize=1.8e-4)
    pm.conducConcentrate = pyo.Param(initialize=149.6e-4)
    pm.conducDilute      = pyo.Param(initialize=149.6e-4)
    pm.costElec          = pyo.Param(initialize=0.08147)

    # Tuned uniform scaling (was mutable=True in V2)
    # - scaleFacFlow: ~5.388e-06 m3/s per cell
    # - scaleFacConc: ~3.967e+02 mol/m3
    pm.scaleFacFlow = pyo.Param(pm.units, initialize={1: 5.388e-06, 2: 5.388e-06, 3: 5.388e-06})
    pm.scaleFacConc = pyo.Param(pm.units, initialize={1: 3.967e+02, 2: 3.967e+02, 3: 3.967e+02})

    # =========================================================================
    # FIRST-STAGE VARIABLES
    # =========================================================================

    # stream Feed: Flowsheet inlet feed -> ED1 inlet (fixed, was mutable=True in V2)
    pm.flowFeed = pyo.Param(initialize=192555 / (1000 * 24 * 60 * 60))   # units: m3/s
    pm.concFeed = pyo.Param(initialize= 1366)                            # units: mg-N/L

    # N recovered in the product over the plant life (see note D)
    pm.tonsNTarget = pyo.Param(initialize=500)   # tonnes N over daysOperation

    pm.molNFeed = pyo.Expression(expr = pm.flowFeed * pm.concFeed/pm.molweightN)                                  # units: mol/s  (= 0.21735)
    pm.molWFeed = pyo.Expression(expr = pm.flowFeed * (pm.densityH2OGM3 - pm.concFeed)/pm.molweightH2OgMol)     # units: mol/s  (= 123.54)

    # all flowsheet level molar flows (mol x Stream x) have units of mol/s
    # stream 1: Mixer1 (feed + recycle from ED2) -> ED1 inlet
    pm.molNStream1 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 10), initialize=0.22)
    pm.molWStream1 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 500), initialize=123.5)

    # stream 2: ED1 dilute outlet -> discharge
    # bounds from the overall balance molNStream2 + molNStream7 = molNFeed (same for W)
    pm.molNStream2 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 0.2174), initialize=0.2)
    pm.molWStream2 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 123.6), initialize=120)

    # Stream 3: ED1 concentrate outlet -> Mixer2
    pm.molNStream3 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 10), initialize=0.22)
    pm.molWStream3 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 500), initialize=10)

    # stream 4: Mixer2 (concentrate from ED1 + recycle from ED3) -> ED2 inlet
    pm.molNStream4 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 10), initialize=0.22)
    pm.molWStream4 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 500), initialize=10)

    # Stream 5: ED2 concentrate outlet -> ED3 inlet
    pm.molNStream5 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 10), initialize=0.22)
    pm.molWStream5 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 500), initialize=5)

    # Stream 6: ED2 dilute -> ED1 recycle
    pm.molNStream6 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 10), initialize=0.01)
    pm.molWStream6 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 500), initialize=1)

    # stream 7: ED3 concentrate outlet -> flowsheet product
    # bounds from the overall balance
    pm.molNStream7 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 0.2174), initialize=0.02)
    pm.molWStream7 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 123.6), initialize=1)

    # Stream 8: ED3 dilute -> ED2 recycle
    pm.molNStream8 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 10), initialize=0.01)
    pm.molWStream8 = pyo.Var(within=pyo.NonNegativeReals, bounds=(1e-5, 500), initialize=1)

    # =========================================================================
    # FIRST-STAGE CONSTRAINTS
    # =========================================================================

    # Mixer 1: Feed + ED2 Dilute Recycle -> ED1 Inlet
    pm.conMolNMixer1 = pyo.Constraint(expr = pm.molNStream1 - pm.molNFeed - pm.molNStream6 == 0)
    pm.conMolWMixer1 = pyo.Constraint(expr = pm.molWStream1 - pm.molWFeed - pm.molWStream6 == 0)

    # Mixer 2: ED1 Concentrate + ED3 Dilute Recycle -> ED2 Inlet
    pm.conMolNMixer2 = pyo.Constraint(expr = pm.molNStream4 - pm.molNStream3 - pm.molNStream8 == 0)
    pm.conMolWMixer2 = pyo.Constraint(expr = pm.molWStream4 - pm.molWStream3 - pm.molWStream8 == 0)

    # Overall balances: streams 2 and 7 are the only exits. Each ED unit conserves N and
    # volume, so N and water moles are conserved too. Redundant, but they help the solver.
    pm.conMolNOverall = pyo.Constraint(expr = pm.molNStream2 + pm.molNStream7 - pm.molNFeed == 0)
    pm.conMolWOverall = pyo.Constraint(expr = pm.molWStream2 + pm.molWStream7 - pm.molWFeed == 0)

    # Purity targets on ED1 dilute outlet (Stream 2) and ED3 concentrate outlet (Stream 7)  (see note B)
    #   conc [mg-N/L] = molN * MW_N * rho / (molN * MW_N + molW * MW_H2O)      (rho in g/m3)
    #   conc >= C  <=>  molN * (rho - C) - (C / MW_N) * molW * MW_H2O >= 0     (linear, exact)
    # divided through by rho for scaling
    pm.conPurityED1 = pyo.Constraint(
        expr=pm.molNStream2 * (1 - 400 / pm.densityH2OGM3) - (400 / pm.molweightN / pm.densityH2OGM3) * pm.molWStream2 * pm.molweightH2OgMol <= 0
    )
    pm.conPurityED3 = pyo.Constraint(
        expr=pm.molNStream7 * (1 - 30000 / pm.densityH2OGM3) - (30000 / pm.molweightN / pm.densityH2OGM3) * pm.molWStream7 * pm.molweightH2OgMol >= 0
    )

    # Concentration caps: conc <= 40000 mg-N/L   (see note A), same form, divided by rho
    pm.conConcUBStream1 = pyo.Constraint(
        expr=pm.molNStream1 * (1 - 40000 / pm.densityH2OGM3) - (40000 / pm.molweightN / pm.densityH2OGM3) * pm.molWStream1 * pm.molweightH2OgMol <= 0
    )
    pm.conConcUBStream2 = pyo.Constraint(
        expr=pm.molNStream2 * (1 - 40000 / pm.densityH2OGM3) - (40000 / pm.molweightN / pm.densityH2OGM3) * pm.molWStream2 * pm.molweightH2OgMol <= 0
    )
    pm.conConcUBStream3 = pyo.Constraint(
        expr=pm.molNStream3 * (1 - 40000 / pm.densityH2OGM3) - (40000 / pm.molweightN / pm.densityH2OGM3) * pm.molWStream3 * pm.molweightH2OgMol <= 0
    )
    pm.conConcUBStream4 = pyo.Constraint(
        expr=pm.molNStream4 * (1 - 40000 / pm.densityH2OGM3) - (40000 / pm.molweightN / pm.densityH2OGM3) * pm.molWStream4 * pm.molweightH2OgMol <= 0
    )
    pm.conConcUBStream5 = pyo.Constraint(
        expr=pm.molNStream5 * (1 - 40000 / pm.densityH2OGM3) - (40000 / pm.molweightN / pm.densityH2OGM3) * pm.molWStream5 * pm.molweightH2OgMol <= 0
    )
    pm.conConcUBStream6 = pyo.Constraint(
        expr=pm.molNStream6 * (1 - 40000 / pm.densityH2OGM3) - (40000 / pm.molweightN / pm.densityH2OGM3) * pm.molWStream6 * pm.molweightH2OgMol <= 0
    )
    pm.conConcUBStream7 = pyo.Constraint(
        expr=pm.molNStream7 * (1 - 40000 / pm.densityH2OGM3) - (40000 / pm.molweightN / pm.densityH2OGM3) * pm.molWStream7 * pm.molweightH2OgMol <= 0
    )
    pm.conConcUBStream8 = pyo.Constraint(
        expr=pm.molNStream8 * (1 - 40000 / pm.densityH2OGM3) - (40000 / pm.molweightN / pm.densityH2OGM3) * pm.molWStream8 * pm.molweightH2OgMol <= 0
    )

    # N recovered in the product (see note D):  molN7 [mol/s] * MW_N * seconds of operation / 1e6 = tonnes
    pm.conTonsN = pyo.Constraint(
        expr=pm.molNStream7 * pm.molweightN * pm.daysOperation * 86400 / 1e6 - pm.tonsNTarget == 0
    )

    # =========================================================================
    # SECOND-STAGE VARIABLES: Unit-Local ED Model Variables for Each Unit
    # =========================================================================

    # Unit-local decision variables
    pm.current              = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(1, 200), initialize={1:20, 2:0.1, 3:35})
    pm.flowSplit            = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0, 1), initialize={1:0.85, 2:0.37, 3:0})
    pm.memLength            = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0.01, 10), initialize={1:0.96, 2:0.01, 3:1.3})
    pm.memWidth             = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0.01, 10), initialize={1:0.2, 2:0.11, 3:0.1})
    pm.thicknessConcentrate = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0.001, 0.01), initialize=0.001)
    pm.thicknessDilute      = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0.001, 0.01), initialize=0.001)

    # Unit-local outlet variables (conc upper bound 7.2 = 40000 mg-N/L / MW_N / scaleFacConc)
    pm.flowOutConcentrateND = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(1e-3, 100), initialize=0.01)
    pm.flowOutDiluteND      = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(1e-3, 10), initialize={1:0.99, 2:0.5, 3:0.5})
    pm.concOutConcentrateND = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(1e-3, 7.2), initialize={1:7, 2:5, 3:1})
    pm.concOutDiluteND      = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(1e-3, 7.2), initialize=0.3)

    # Unit-local voltage and resistance
    pm.voltCellPair    = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0, 5), initialize={1:0.38, 2:0.33, 3:0.63})
    pm.resConcentrate  = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(10**-6, 10**-2), initialize=1e-3)
    pm.resDilute       = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(10**-6, 10**-2), initialize=1e-3)
    pm.voltNonOhmicCEM = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(10**-4,0.25), initialize=0.01)
    pm.voltNonOhmicAEM = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(10**-4,0.25), initialize=0.01)

    # Unit-local cost variables (costTotal removed, it was unused)
    pm.capex     = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0, 1e6), initialize=1e3)
    pm.opex1     = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0, 1e6), initialize=1e3)
    pm.opex2     = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0, 1e6), initialize=1e3)

    # ---- NEW: intermediate quantities as Vars (were Expressions in V2) ------
    # Bounds are derived from the bounds above and the model equations.

    # membrane area (m2) and current density (A/m2)
    #   currentDensity upper: I_max / A_min = 2e6 (no limiting current constraint without CP)
    pm.membraneArea   = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(1e-4, 100), initialize=0.2)
    pm.currentDensity = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0.01, 2e6), initialize=100)

    # unit inlet: total flow (ND, per cell: flowInED / (numCells * scaleFacFlow)) and concentration (ND)
    pm.flowInEDND = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(1e-7, 3.4), initialize=0.8)
    pm.concInEDND = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(2.7e-6, 7.2), initialize=0.25)

    # inlet flow to each channel (ND, per cell)
    pm.flowInConcND = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0, 3.4), initialize=0.4)
    pm.flowInDilND  = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0, 3.4), initialize=0.4)

    # outlet solute flows (ND): flowOutND * concOutND   (upper: molN_max / (scaleFacConc*scaleFacFlow*numCells))
    pm.nOutConcentrateND = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(1e-6, 9.4), initialize=0.5)
    pm.nOutDiluteND      = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(1e-6, 9.4), initialize=0.15)

    # Reynolds number, dilute channel (only the dilute friction factor needs it)
    pm.reDil = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(5e-4, 7.3e3), initialize=30)

    # bulk average concentrations (mol/m3)
    pm.avgConcConc = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0.19, 2856), initialize=250)
    pm.avgConcDil  = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0.19, 2856), initialize=100)

    # concentration difference across the membranes: avgConcConc - avgConcDil
    # (> 0 because voltNonOhmic >= 1e-4 in the Donnan equation)
    pm.diffConc = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0, 2856), initialize=150)

    # fluxes (ND): fluxIonsTotal / (scaleFacFlow*scaleFacConc), fluxWaterTotal / scaleFacFlow
    pm.fluxIonsTotalND  = pyo.Var(pm.units, bounds=(-9.4e4, 9.4e4), initialize=0.2)
    pm.fluxWaterTotalND = pyo.Var(pm.units, bounds=(-3.6e4, 3.6e4), initialize=0.01)

    # transfer through the membrane area (ND): flux * area
    pm.transIonsND  = pyo.Var(pm.units, bounds=(-9.4, 9.4), initialize=0.04)
    pm.transWaterND = pyo.Var(pm.units, bounds=(-3.6, 3.6), initialize=0.002)

    # pumping cost of each channel ($), opex2 = opex2Conc + opex2Dil
    pm.opex2Conc = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0, 1e6), initialize=1)
    pm.opex2Dil  = pyo.Var(pm.units, within=pyo.NonNegativeReals, bounds=(0, 1e6), initialize=1)


    ######################################################################################################
    # CONSTRUCT CONSTRAINTS
    ######################################################################################################

    # ---- membrane area and current density ----------------------------------
    def membraneAreaRule(m, unitIdx):
        return m.membraneArea[unitIdx] - m.memLength[unitIdx] * m.memWidth[unitIdx] == 0
    pm.conMembraneArea = pyo.Constraint(pm.units, rule=membraneAreaRule)

    def currentDensityRule(m, unitIdx):
        return m.currentDensity[unitIdx] * m.membraneArea[unitIdx] - m.current[unitIdx] == 0
    pm.conCurrentDensity = pyo.Constraint(pm.units, rule=currentDensityRule)

    # ---- unit inlet from the flowsheet streams --------------------------------
    # flowInED (m3/s) = (molN * MW_N + molW * MW_H2O) / rho,   flowInEDND = flowInED / (numCells * scaleFacFlow)
    def flowInEDRule(m, unitIdx):
        if unitIdx == 1:
            return m.flowInEDND[unitIdx] * m.numCells * m.scaleFacFlow[unitIdx] * m.densityH2OGM3 - (m.molNStream1 * m.molweightN + m.molWStream1 * m.molweightH2OgMol) == 0
        if unitIdx == 2:
            return m.flowInEDND[unitIdx] * m.numCells * m.scaleFacFlow[unitIdx] * m.densityH2OGM3 - (m.molNStream4 * m.molweightN + m.molWStream4 * m.molweightH2OgMol) == 0
        return m.flowInEDND[unitIdx] * m.numCells * m.scaleFacFlow[unitIdx] * m.densityH2OGM3 - (m.molNStream5 * m.molweightN + m.molWStream5 * m.molweightH2OgMol) == 0
    pm.conFlowInED = pyo.Constraint(pm.units, rule=flowInEDRule)

    # concInED * flowInED = molN   (instead of concInED = molN / flowInED)
    def concInEDRule(m, unitIdx):
        if unitIdx == 1:
            return m.concInEDND[unitIdx] * m.scaleFacConc[unitIdx] * m.flowInEDND[unitIdx] * m.numCells * m.scaleFacFlow[unitIdx] - m.molNStream1 == 0
        if unitIdx == 2:
            return m.concInEDND[unitIdx] * m.scaleFacConc[unitIdx] * m.flowInEDND[unitIdx] * m.numCells * m.scaleFacFlow[unitIdx] - m.molNStream4 == 0
        return m.concInEDND[unitIdx] * m.scaleFacConc[unitIdx] * m.flowInEDND[unitIdx] * m.numCells * m.scaleFacFlow[unitIdx] - m.molNStream5 == 0
    pm.conConcInED = pyo.Constraint(pm.units, rule=concInEDRule)

    def flowInConcRule(m, unitIdx):
        return m.flowInConcND[unitIdx] - m.flowSplit[unitIdx] * m.flowInEDND[unitIdx] == 0
    pm.conFlowInConc = pyo.Constraint(pm.units, rule=flowInConcRule)

    def flowInDilRule(m, unitIdx):
        return m.flowInDilND[unitIdx] - (1 - m.flowSplit[unitIdx]) * m.flowInEDND[unitIdx] == 0
    pm.conFlowInDil = pyo.Constraint(pm.units, rule=flowInDilRule)

    # ---- outlet solute flows ----------------------------------------------------
    def nOutConcentrateRule(m, unitIdx):
        return m.nOutConcentrateND[unitIdx] - m.flowOutConcentrateND[unitIdx] * m.concOutConcentrateND[unitIdx] == 0
    pm.conNOutConcentrate = pyo.Constraint(pm.units, rule=nOutConcentrateRule)

    def nOutDiluteRule(m, unitIdx):
        return m.nOutDiluteND[unitIdx] - m.flowOutDiluteND[unitIdx] * m.concOutDiluteND[unitIdx] == 0
    pm.conNOutDilute = pyo.Constraint(pm.units, rule=nOutDiluteRule)

    # ---- Reynolds number (dilute) -------------------------------------------------
    # V2: u = 0.5 * (Fout + Fin) / (W * delta),  Re = rho * u * 2 * delta / mu
    #  => Re * W = (rho / mu) * (Fout + Fin)     (delta cancels)
    def reDilRule(m, unitIdx):
        return m.reDil[unitIdx] * m.memWidth[unitIdx] - (m.densityManure / m.viscosityManure) * m.scaleFacFlow[unitIdx] * (m.flowOutDiluteND[unitIdx] + m.flowInDilND[unitIdx]) == 0
    pm.conReDil = pyo.Constraint(pm.units, rule=reDilRule)

    # ---- bulk average concentrations ------------------------------------------
    def avgConcConcRule(m, unitIdx):
        return m.avgConcConc[unitIdx] - 0.5 * (m.concOutConcentrateND[unitIdx] * m.scaleFacConc[unitIdx] + m.concInEDND[unitIdx] * m.scaleFacConc[unitIdx]) == 0
    pm.conAvgConcConc = pyo.Constraint(pm.units, rule=avgConcConcRule)

    def avgConcDilRule(m, unitIdx):
        return m.avgConcDil[unitIdx] - 0.5 * (m.concOutDiluteND[unitIdx] * m.scaleFacConc[unitIdx] + m.concInEDND[unitIdx] * m.scaleFacConc[unitIdx]) == 0
    pm.conAvgConcDil = pyo.Constraint(pm.units, rule=avgConcDilRule)

    def diffConcRule(m, unitIdx):
        return m.diffConc[unitIdx] - m.avgConcConc[unitIdx] + m.avgConcDil[unitIdx] == 0
    pm.conDiffConc = pyo.Constraint(pm.units, rule=diffConcRule)

    # ---- resistances ------------------------------------------------------------
    def resConcRule(m, unitIdx):
        return m.resConcentrate[unitIdx] * m.conducConcentrate * m.avgConcConc[unitIdx] - m.thicknessConcentrate[unitIdx] == 0
    pm.resConcConstraint = pyo.Constraint(pm.units, rule=resConcRule)

    def resDilRule(m, unitIdx):
        return m.resDilute[unitIdx] * m.conducDilute * m.avgConcDil[unitIdx] - m.thicknessDilute[unitIdx] == 0
    pm.resDilConstraint = pyo.Constraint(pm.units, rule=resDilRule)

    # ---- Donnan potential, log form -----------------------------------------------
    # V2: exp(V * F / (p * R * T)) * avgConcDil - avgConcConc == 0
    #  => V * F / (p * R * T) - log(avgConcConc) + log(avgConcDil) == 0
    def voltNonOhmicCEMRule(m, unitIdx):
        return m.voltNonOhmicCEM[unitIdx] * m.faraday / (m.permSelCEM * m.Rg * m.temp) - pyo.log(m.avgConcConc[unitIdx]) + pyo.log(m.avgConcDil[unitIdx]) == 0
    pm.voltNonOhmicCEMConstraint = pyo.Constraint(pm.units, rule=voltNonOhmicCEMRule)

    def voltNonOhmicAEMRule(m, unitIdx):
        return m.voltNonOhmicAEM[unitIdx] * m.faraday / (m.permSelAEM * m.Rg * m.temp) - pyo.log(m.avgConcConc[unitIdx]) + pyo.log(m.avgConcDil[unitIdx]) == 0
    pm.voltNonOhmicAEMConstraint = pyo.Constraint(pm.units, rule=voltNonOhmicAEMRule)

    # ---- fluxes -------------------------------------------------------------------
    # V2: fluxIonsTotal = condFlux + diffFluxAEM + diffFluxCEM
    #     condFlux    = (transCEM - (1 - transAEM)) * j / F
    #     diffFluxAEM = -(saltDiffAEM / thicknessAEM) * (avgConcConc - avgConcDil)
    #     diffFluxCEM = -(saltDiffCEM / thicknessCEM) * (avgConcConc - avgConcDil)
    # (divided through by scaleFacFlow * scaleFacConc)
    def fluxIonsTotalRule(m, unitIdx):
        return m.fluxIonsTotalND[unitIdx] - (
            (m.transCEM - (1 - m.transAEM)) / m.faraday / (m.scaleFacFlow[unitIdx] * m.scaleFacConc[unitIdx]) * m.currentDensity[unitIdx]
            - (m.saltDiffAEM / m.thicknessAEM) / (m.scaleFacFlow[unitIdx] * m.scaleFacConc[unitIdx]) * m.diffConc[unitIdx]
            - (m.saltDiffCEM / m.thicknessCEM) / (m.scaleFacFlow[unitIdx] * m.scaleFacConc[unitIdx]) * m.diffConc[unitIdx]) == 0
    pm.conFluxIonsTotal = pyo.Constraint(pm.units, rule=fluxIonsTotalRule)

    # V2: fluxWaterTotal = osmWaterFluxAEM + osmWaterFluxCEM + eosmWaterFlux
    # (divided through by scaleFacFlow)
    def fluxWaterTotalRule(m, unitIdx):
        return m.fluxWaterTotalND[unitIdx] - (
            m.waterPermAEM * m.vantHoffNumber * m.Rg * m.temp * m.osmoticCoeff / m.scaleFacFlow[unitIdx] * m.diffConc[unitIdx]
            + m.waterPermCEM * m.vantHoffNumber * m.Rg * m.temp * m.osmoticCoeff / m.scaleFacFlow[unitIdx] * m.diffConc[unitIdx]
            + m.waterTransNumber * m.molweightH2O / m.densityH2O * m.scaleFacConc[unitIdx] * m.fluxIonsTotalND[unitIdx]) == 0
    pm.conFluxWaterTotal = pyo.Constraint(pm.units, rule=fluxWaterTotalRule)

    # flux * membrane area
    def transIonsRule(m, unitIdx):
        return m.transIonsND[unitIdx] - m.fluxIonsTotalND[unitIdx] * m.membraneArea[unitIdx] == 0
    pm.conTransIons = pyo.Constraint(pm.units, rule=transIonsRule)

    def transWaterRule(m, unitIdx):
        return m.transWaterND[unitIdx] - m.fluxWaterTotalND[unitIdx] * m.membraneArea[unitIdx] == 0
    pm.conTransWater = pyo.Constraint(pm.units, rule=transWaterRule)

    # ---- mass and component balances --------------------------------------------
    # same as V2, divided through by scaleFacFlow (and scaleFacConc)
    def massBalConcentrateRule(m, unitIdx):
        return m.flowOutConcentrateND[unitIdx] - m.flowInConcND[unitIdx] - m.transWaterND[unitIdx] - \
               (m.molweightNH4Cl * 0.001 / m.densityH2O) * m.scaleFacConc[unitIdx] * m.transIonsND[unitIdx] == 0
    pm.conMassBalConc = pyo.Constraint(pm.units, rule=massBalConcentrateRule)

    def massBalDiluteRule(m, unitIdx):
        return m.flowOutDiluteND[unitIdx] - m.flowInDilND[unitIdx] + m.transWaterND[unitIdx] + \
               (m.molweightNH4Cl * 0.001 / m.densityH2O) * m.scaleFacConc[unitIdx] * m.transIonsND[unitIdx] == 0
    pm.conMassBalDil = pyo.Constraint(pm.units, rule=massBalDiluteRule)

    # inlet solute: flowInConc * concIn = flowSplit * flowInED / numCells * molN / flowInED = flowSplit * molN / numCells
    def compBalConcentrateRule(m, unitIdx):
        if unitIdx == 1:
            molNIn = m.molNStream1
        elif unitIdx == 2:
            molNIn = m.molNStream4
        else:
            molNIn = m.molNStream5
        return m.nOutConcentrateND[unitIdx] - m.transIonsND[unitIdx] - \
               m.flowSplit[unitIdx] * molNIn / (m.numCells * m.scaleFacFlow[unitIdx] * m.scaleFacConc[unitIdx]) == 0
    pm.conCompBalConc = pyo.Constraint(pm.units, rule=compBalConcentrateRule)

    def compBalDiluteRule(m, unitIdx):
        if unitIdx == 1:
            molNIn = m.molNStream1
        elif unitIdx == 2:
            molNIn = m.molNStream4
        else:
            molNIn = m.molNStream5
        return m.nOutDiluteND[unitIdx] + m.transIonsND[unitIdx] - \
               (1 - m.flowSplit[unitIdx]) * molNIn / (m.numCells * m.scaleFacFlow[unitIdx] * m.scaleFacConc[unitIdx]) == 0
    pm.conCompBalDil = pyo.Constraint(pm.units, rule=compBalDiluteRule)

    # ---- voltage ------------------------------------------------------------------
    def voltageRule(m, unitIdx):
        return m.voltCellPair[unitIdx] - m.voltNonOhmicCEM[unitIdx] - m.voltNonOhmicAEM[unitIdx] - \
               (m.resConcentrate[unitIdx] + m.resDilute[unitIdx] + m.resCEM + m.resAEM) * m.currentDensity[unitIdx] == 0
    pm.conVoltage = pyo.Constraint(pm.units, rule=voltageRule)

    # ---- costs ----------------------------------------------------------------------
    def capexRule(m, unitIdx):
        return m.capex[unitIdx] == 6800 * m.membraneArea[unitIdx] + 2 * 100 * (m.numCells - 2) * m.membraneArea[unitIdx]
    pm.conCapex = pyo.Constraint(pm.units, rule=capexRule)

    # V2: voltBlank = resBlank * I / A = resBlank * j
    def opex1Rule(m, unitIdx):
        voltBlank = m.resBlank * m.currentDensity[unitIdx]
        voltTotal = voltBlank + m.numCells * m.voltCellPair[unitIdx]
        return m.opex1[unitIdx] == m.costElec * (24 * 10**-3) * voltTotal * m.current[unitIdx] * m.daysOperation
    pm.conOpex1 = pyo.Constraint(pm.units, rule=opex1Rule)

    # V2: presDrop = rho * f * L * u**2 / (4 * delta),  u = 0.5 * Fsum / (W * delta),  Fsum = Fout + Fin
    #     pumping cost = costElec * 0.024 * numCells * daysOperation * presDrop * Fsum / 2,  Re = rho * Fsum / (W * mu)
    #   conc, f = 1400 / Re:        presDrop1 * Fsum / 2 = 43.75 * mu * L * Fsum**2 / (W * delta**3)
    #   dil,  f = 104.5 / Re**0.37: presDrop2 * Fsum / 2 = 104.5 * mu * L * Fsum**2 * Re**0.63 / (32 * W * delta**3)
    # with Fsum = (flowOutND + flowInND) * scaleFacFlow and delta written in mm (1000 * delta)
    # so that every coefficient is O(0.1 - 10):
    #   opex2Conc * W * (1000*delta)**3 = costFac * 1e9 * 43.75        * L * FsumND**2
    #   opex2Dil  * W * (1000*delta)**3 = costFac * 1e9 * 104.5 / 32   * L * FsumND**2 * Re**0.63
    #   costFac = costElec * 0.024 * numCells * daysOperation * mu * scaleFacFlow**2
    def pumpConcRule(m, unitIdx):
        costFac = m.costElec * (24 * 10**-3) * m.numCells * m.daysOperation * m.viscosityManure * m.scaleFacFlow[unitIdx]**2
        return m.opex2Conc[unitIdx] * m.memWidth[unitIdx] * (1000 * m.thicknessConcentrate[unitIdx])**3 - \
               costFac * 1e9 * 43.75 * m.memLength[unitIdx] * (m.flowOutConcentrateND[unitIdx] + m.flowInConcND[unitIdx])**2 == 0
    pm.conPumpConc = pyo.Constraint(pm.units, rule=pumpConcRule)

    def pumpDilRule(m, unitIdx):
        costFac = m.costElec * (24 * 10**-3) * m.numCells * m.daysOperation * m.viscosityManure * m.scaleFacFlow[unitIdx]**2
        return m.opex2Dil[unitIdx] * m.memWidth[unitIdx] * (1000 * m.thicknessDilute[unitIdx])**3 - \
               costFac * 1e9 * 104.5 / 32 * m.memLength[unitIdx] * (m.flowOutDiluteND[unitIdx] + m.flowInDilND[unitIdx])**2 * m.reDil[unitIdx]**0.63 == 0
    pm.conPumpDil = pyo.Constraint(pm.units, rule=pumpDilRule)

    def opex2Rule(m, unitIdx):
        return m.opex2[unitIdx] == m.opex2Conc[unitIdx] + m.opex2Dil[unitIdx]
    pm.conopex2 = pyo.Constraint(pm.units, rule=opex2Rule)

    # ---- geometry (see note C) ------------------------------------------------------
    def aspectRatioRule(m, unitIdx):
        return m.memWidth[unitIdx] - m.memLength[unitIdx] <= 0
    pm.conAspectRatio = pyo.Constraint(pm.units, rule=aspectRatioRule)

    # OPTIONAL: minimum mean velocity in each channel, u = 0.5 * Fsum / (W * delta) >= uMin [m/s]
    # (typical ED stacks run at 1-10 cm/s). Written without division:
    # uMin = 0.01
    # def minVelConcRule(m, unitIdx):
    #     return 0.5 * m.scaleFacFlow[unitIdx] * (m.flowOutConcentrateND[unitIdx] + m.flowInConcND[unitIdx]) - uMin * m.memWidth[unitIdx] * m.thicknessConcentrate[unitIdx] >= 0
    # pm.conMinVelConc = pyo.Constraint(pm.units, rule=minVelConcRule)
    # def minVelDilRule(m, unitIdx):
    #     return 0.5 * m.scaleFacFlow[unitIdx] * (m.flowOutDiluteND[unitIdx] + m.flowInDilND[unitIdx]) - uMin * m.memWidth[unitIdx] * m.thicknessDilute[unitIdx] >= 0
    # pm.conMinVelDil = pyo.Constraint(pm.units, rule=minVelDilRule)


    # convert outlet flows and concentrations to molar flows for flowsheet-level linking
    #   molN = concStream * flowStream = (concOutND * scaleFacConc) * (flowOutND * scaleFacFlow * numCells)
    #        = nOutND * scaleFacConc * scaleFacFlow * numCells
    #   molW = flowStream * (rho - concStream * MW_N) / MW_H2O
    #        = scaleFacFlow * numCells * (flowOutND * rho - nOutND * scaleFacConc * MW_N) / MW_H2O
    # All linear now.

    # unit 1 outlets: stream 2 (dilute), stream 3 (concentrate)
    def conMolNStream2Rule(m, unitIdx):
        if unitIdx != 1:
            return pyo.Constraint.Skip
        return m.molNStream2 == m.nOutDiluteND[1] * m.scaleFacConc[1] * m.scaleFacFlow[1] * m.numCells
    pm.conMolNStream2 = pyo.Constraint(pm.units, rule=conMolNStream2Rule)   # units: mol/s
    def conMolWStream2Rule(m, unitIdx):
        if unitIdx != 1:
            return pyo.Constraint.Skip
        return m.molWStream2 == m.scaleFacFlow[1] * m.numCells * (m.flowOutDiluteND[1] * m.densityH2OGM3 - m.nOutDiluteND[1] * m.scaleFacConc[1] * m.molweightN) / m.molweightH2OgMol
    pm.conMolWStream2 = pyo.Constraint(pm.units, rule=conMolWStream2Rule)   # units: mol/s

    def conMolNStream3Rule(m, unitIdx):
        if unitIdx != 1:
            return pyo.Constraint.Skip
        return m.molNStream3 == m.nOutConcentrateND[1] * m.scaleFacConc[1] * m.scaleFacFlow[1] * m.numCells
    pm.conMolNStream3 = pyo.Constraint(pm.units, rule=conMolNStream3Rule)   # units: mol/s
    def conMolWStream3Rule(m, unitIdx):
        if unitIdx != 1:
            return pyo.Constraint.Skip
        return m.molWStream3 == m.scaleFacFlow[1] * m.numCells * (m.flowOutConcentrateND[1] * m.densityH2OGM3 - m.nOutConcentrateND[1] * m.scaleFacConc[1] * m.molweightN) / m.molweightH2OgMol
    pm.conMolWStream3 = pyo.Constraint(pm.units, rule=conMolWStream3Rule)   # units: mol/s

    # unit 2 outlets: stream 5 (concentrate), stream 6 (dilute)
    def conMolNStream5Rule(m, unitIdx):
        if unitIdx != 2:
            return pyo.Constraint.Skip
        return m.molNStream5 == m.nOutConcentrateND[2] * m.scaleFacConc[2] * m.scaleFacFlow[2] * m.numCells
    pm.conMolNStream5 = pyo.Constraint(pm.units, rule=conMolNStream5Rule)   # units: mol/s
    def conMolWStream5Rule(m, unitIdx):
        if unitIdx != 2:
            return pyo.Constraint.Skip
        return m.molWStream5 == m.scaleFacFlow[2] * m.numCells * (m.flowOutConcentrateND[2] * m.densityH2OGM3 - m.nOutConcentrateND[2] * m.scaleFacConc[2] * m.molweightN) / m.molweightH2OgMol
    pm.conMolWStream5 = pyo.Constraint(pm.units, rule=conMolWStream5Rule)   # units: mol/s

    def conMolNStream6Rule(m, unitIdx):
        if unitIdx != 2:
            return pyo.Constraint.Skip
        return m.molNStream6 == m.nOutDiluteND[2] * m.scaleFacConc[2] * m.scaleFacFlow[2] * m.numCells
    pm.conMolNStream6 = pyo.Constraint(pm.units, rule=conMolNStream6Rule)   # units: mol/s
    def conMolWStream6Rule(m, unitIdx):
        if unitIdx != 2:
            return pyo.Constraint.Skip
        return m.molWStream6 == m.scaleFacFlow[2] * m.numCells * (m.flowOutDiluteND[2] * m.densityH2OGM3 - m.nOutDiluteND[2] * m.scaleFacConc[2] * m.molweightN) / m.molweightH2OgMol
    pm.conMolWStream6 = pyo.Constraint(pm.units, rule=conMolWStream6Rule)   # units: mol/s

    # unit 3 outlets: stream 7 (concentrate), stream 8 (dilute)
    def conMolNStream7Rule(m, unitIdx):
        if unitIdx != 3:
            return pyo.Constraint.Skip
        return m.molNStream7 == m.nOutConcentrateND[3] * m.scaleFacConc[3] * m.scaleFacFlow[3] * m.numCells
    pm.conMolNStream7 = pyo.Constraint(pm.units, rule=conMolNStream7Rule)   # units: mol/s
    def conMolWStream7Rule(m, unitIdx):
        if unitIdx != 3:
            return pyo.Constraint.Skip
        return m.molWStream7 == m.scaleFacFlow[3] * m.numCells * (m.flowOutConcentrateND[3] * m.densityH2OGM3 - m.nOutConcentrateND[3] * m.scaleFacConc[3] * m.molweightN) / m.molweightH2OgMol
    pm.conMolWStream7 = pyo.Constraint(pm.units, rule=conMolWStream7Rule)   # units: mol/s

    def conMolNStream8Rule(m, unitIdx):
        if unitIdx != 3:
            return pyo.Constraint.Skip
        return m.molNStream8 == m.nOutDiluteND[3] * m.scaleFacConc[3] * m.scaleFacFlow[3] * m.numCells
    pm.conMolNStream8 = pyo.Constraint(pm.units, rule=conMolNStream8Rule)   # units: mol/s
    def conMolWStream8Rule(m, unitIdx):
        if unitIdx != 3:
            return pyo.Constraint.Skip
        return m.molWStream8 == m.scaleFacFlow[3] * m.numCells * (m.flowOutDiluteND[3] * m.densityH2OGM3 - m.nOutDiluteND[3] * m.scaleFacConc[3] * m.molweightN) / m.molweightH2OgMol
    pm.conMolWStream8 = pyo.Constraint(pm.units, rule=conMolWStream8Rule)   # units: mol/s

    if returnPyomoModel:
        return pm

    # =========================================================================
    # OBJECTIVE: Minimize total cost across all units
    # =========================================================================
    builder = StoModelBuilder('pyomo', name='EDUnit', m_type='NLP', hint=False)
    scenarios = list(pm.units)
    var1_names = ["molNStream1","molWStream1","molNStream2","molWStream2","molNStream3","molWStream3",
                  "molNStream4","molWStream4","molNStream5","molWStream5","molNStream6","molWStream6","molNStream7","molWStream7","molNStream8","molWStream8"]
    con1_names = ["conMolNMixer1","conMolWMixer1","conMolNMixer2","conMolWMixer2",
                  "conMolNOverall","conMolWOverall",
                  "conPurityED1","conPurityED3",
                  "conTonsN",
                  "conConcUBStream1", "conConcUBStream2", "conConcUBStream3", "conConcUBStream4",
                  "conConcUBStream5", "conConcUBStream6", "conConcUBStream7", "conConcUBStream8"
                  ]


    def _obj(m, unitIdx):
        return (m.capex[unitIdx] + m.opex1[unitIdx] + m.opex2[unitIdx])


    objs = {s: _obj for s in scenarios}
    _content = {
        'pm': pm,
        'y_set': var1_names,
        'scenarios': scenarios,
        'con_1': con1_names,
        'objs': objs,
        'obj_sense': 1
    }

    sto_m = builder.build(**_content)

    return sto_m