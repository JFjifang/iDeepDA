
# Driver file for single sample data inversion using forward foraminifera PSM


############################################################################################
# Load libraries 
library(rjags)
library(R2jags)
library(tidyverse)
############################################################################################

############################################################################################
#    INPUT TO PASS TO JAGS
############################################################################################    
# Input approximate % of calcite non-primary (recrystallized), with 1sd uncertainty,
# and estimated Dd18O of primary-inorganic (secondary) calcite
seccal = 60         # Percent recrystallized
seccal.u = 5        # 1sd % recrystallized
d18Oseccal = 0.85   # Calculated following Edgar et al. (2015)

# sea surface pH sensitivity of d18O planktic foram (Dd18O/DpH; Spero et al., 1997 for symbiont-bearing O. universa = -0.89)
d18O_pHcorr.avg = 0
d18O_pHcorr.sd = 0

############################################################################################  
# Mg/Ca SST proxy vital effects and calibration parameters 

# Nonlinearity of the relationship b/w shell and Mg/Casw (Haynes et al. 2023, T. sacculifer) 
Hp.mean = 0.74      
Hp.sd = 0.05         

# Modern (pre-corrected) pre-exponential constant in Mg/Ca-SST calibration (Anand et al., 2003; Evans et al., 2016) 
Bmod.mean = 0.38    
Bmod.sd = 0.02      

# Exponential constant in Mg/Ca-SST calibration (all species regression of Gray and Evans 2019), with 
# expanded uncertainty (10 times the sd of their regression) for low (P-E) Mg/Casw
A.mean = 0.061  
A.sd = 0.005     

# sea surface pH sensitivty of Mg/Ca planktic foram (as a percent change per 0.1 pH unit)
mgca_pHcorr.avg = 0
mgca_pHcorr.sd = 0


############################################################################################  
# Modern d11Bforam-d11Bborate "vital effect" calibration

# Use either one d11B isotope measurement or a paired same-site measurement.
# In single mode, only the selected species likelihood is active.
boron.mode = "single"           # "single" or "paired"
single.boron.species = "Grub"   # "Grub" or "Tsac", used when boron.mode == "single"

# Adjust the offset 'c' for paleo application.
c.correction1 = -3.76   # G. ruber / M. vel style correction , shallower
c.correction2 = -2.8    # T. sacculifer correction

# Optional weak intercept optimization for single-isotope use.
# c.offset is estimated in JAGS and added to c.correction1/2. Keep the sd finite;
# with one d11B value, pH and c are partially confounded, so this prior controls
# how much the intercept is allowed to move.
optimize.intercept = 1
c.offset.mean = 0
c.offset.sd = 0.5
c.offset.lower = -1.5
c.offset.upper = 1.5

# G. ruber 
m.Grub = 0.62     # mean "m" value for G. ruber distribution
m.Grubu = 0.055   # s.d. for "m" value for G. ruber distribution
c.Grub = 9.52     # mean "c" value for G. ruber distribution
c.Grubu = 1.01    # s.d. for "c" value for G. ruber distribution

# T. sacculifer
m.Tsac = 0.73     # mean "m" value for T. sacculifer distribution
m.Tsacu = 0.04    # s.d. for "m" value for T. sacculifer distribution
c.Tsac = 6.42     # mean "c" value for T. sacculifer distribution
c.Tsacu = 0.82    # s.d. for "c" value for T. sacculifer distribution


############################################################################################
# Input environmental priors

sal.m = 33.69  # 33.69 for both [Li et al., 2024]  
sal.p = 1/0.01^2  # sigma=0.01 for pre;0.02 for peak

tempC.m = 27.7 # 27.7 for pre;34.4 for peak [Li et al., 2024]  
tempC.p = 1/1^2 # 0.9 for pre;1.0 for peak

xca.m = 17.3 # 21.41 @ 59 Ma, 20.84 @ 56 Ma [Holland et al. (2020); i.e., -0.00019*dt]
              # calibrated by [Zeebe et al.,2019]: 17.3
xca.p = 1/1.27^2 # calibrated by [Zeebe et al.,2019]: 1.27

xmg.m = 35.1 # ~37 throughout LPEE, OR 68.51 @59 and 37 @ 56 (i.e., -0.00274*dt); paired benthic Mg/Ca+d18O from Shatsky suggest large decrease in Mg/Casw during LPEE; max Cenozoic change in Mg is 2.74/Myr
              # calibrated by [Zeebe et al.,2019]: 35.1
xmg.p = 1/2.4^2 # calibrated by [Zeebe et al.,2019]: 2.4

xso4.m = 13.7 # calibrated by [Zeebe et al.,2019]: 13.7
xso4.p = 1/2^2 # calibrated by [Zeebe et al.,2019]: 2

d11Bsw.m = 38.45
d11Bsw.p = 1/0.5^2

d18Osw.m = -0.37 # values for different sites, from simulations of [Zhu et al.,2019]
d18Osw.p = 1/0.05^2

# pH.l = 7.2 # 7.5-8.0 for pre; 7.2-7.55 for peak [Li et al., 2024]  
# pH.u = 7.55
# pH.l = 7.5
# pH.u = 8
pH.prior.mean = 7.723 # values for different sites, from simulations of petm040/041
pH.prior.sd = 0.2

dic.m = 0.002
dic.sd = 0.00001
  
DDco3.m = 50
DDco3.sd = 1

# pH_draws <- as.numeric(jout$BUGSoutput$sims.list$pH)
# 
# mean(pH_draws)
# median(pH_draws)
# sd(pH_draws)
# quantile(pH_draws, c(0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975))
############################################################################################
# These parameters will be recorded in the output
parms <- c("sal", "tempC", "press", "xca", "xmg", "xso4", "d11Bsw", "d18Osw", "pco2", "dic", 
           "pH", "m.1", "m.2", "c.1", "c.2", "c.offset", "c.final.1", "c.final.2",
           "alpha", "d11Bb", "d11Bf.1", "d11Bf.2", "d18Of", "mgcaf")


############################################################################################
# Input single sample dataset 
d11Bf.data = 15.73
d11Bfu.data = 0.225

# Optional paired inputs. These are used only when boron.mode == "paired".
d11Bf.data1 = 12.675
d11Bfu.data1 = 0.125
d11Bf.data2 = 12.675
d11Bfu.data2 = 0.125
d18Of.data = -1.3567
mgcaf.data = 3.53
mgcafu.data = 0.07

if (!boron.mode %in% c("single", "paired")) {
  stop("boron.mode must be 'single' or 'paired'")
}

if (!single.boron.species %in% c("Grub", "Tsac")) {
  stop("single.boron.species must be 'Grub' or 'Tsac'")
}

if (!optimize.intercept %in% c(0, 1)) {
  stop("optimize.intercept must be 0 or 1")
}

if (c.offset.sd <= 0) {
  stop("c.offset.sd must be > 0")
}

if (c.offset.lower >= c.offset.upper) {
  stop("c.offset.lower must be smaller than c.offset.upper")
}

if (boron.mode == "single") {
  use.d11B1 = as.numeric(single.boron.species == "Grub")
  use.d11B2 = as.numeric(single.boron.species == "Tsac")
  d11Bf.data1 = d11Bf.data
  d11Bfu.data1 = d11Bfu.data
  d11Bf.data2 = d11Bf.data
  d11Bfu.data2 = d11Bfu.data
} else {
  use.d11B1 = 1
  use.d11B2 = 1
}
  

############################################################################################
# Data to pass to jags
data <- list("d11Bf.data1" = d11Bf.data1, 
             "d11Bfu.data1" = d11Bfu.data1, 
             "d11Bf.data2" = d11Bf.data2, 
             "d11Bfu.data2" = d11Bfu.data2, 
             "d18Of.data" = d18Of.data, 
             "mgcaf.data" = mgcaf.data,
             "mgcafu.data" = mgcafu.data,
             "m.Grub" = m.Grub,
             "m.Grubu" = m.Grubu,
             "c.Grub" = c.Grub,
             "c.Grubu" = c.Grubu,
             "m.Tsac" = m.Tsac,
             "m.Tsacu" = m.Tsacu,
             "c.Tsac" = c.Tsac,
             "c.Tsacu" = c.Tsacu,
             "seccal" = seccal, 
             "seccal.u" = seccal.u, 
             "d18Oseccal" = d18Oseccal, 
             "c.correction1" = c.correction1,
             "c.correction2" = c.correction2,
             "use.d11B1" = use.d11B1,
             "use.d11B2" = use.d11B2,
             "optimize.intercept" = optimize.intercept,
             "c.offset.mean" = c.offset.mean,
             "c.offset.sd" = c.offset.sd,
             "c.offset.lower" = c.offset.lower,
             "c.offset.upper" = c.offset.upper,
             "Hp.mean" = Hp.mean, 
             "Hp.sd" = Hp.sd, 
             "Bmod.mean" = Bmod.mean, 
             "Bmod.sd" = Bmod.sd, 
             "A.mean" = A.mean, 
             "A.sd" = A.sd,
             "sal.m" = sal.m,  
             "sal.p" = sal.p,   
             "tempC.m" = tempC.m, 
             "tempC.p" = tempC.p,
             "xca.m" = xca.m,
             "xca.p" = xca.p,
             "xmg.m" = xmg.m,
             "xmg.p" = xmg.p,
             "xso4.m" = xso4.m,
             "xso4.p" = xso4.p,
             "d11Bsw.m" = d11Bsw.m,
             "d11Bsw.p" = d11Bsw.p,
             "d18Osw.m" = d18Osw.m,
             "d18Osw.p" = d18Osw.p,
             # "pH.l" = pH.l,  
             # "pH.u" = pH.u,
             "pH.prior.mean" = pH.prior.mean,
             "pH.prior.sd" = pH.prior.sd,
             "dic.m" = dic.m,
             "dic.sd" = dic.sd,
             "DDco3.m" = DDco3.m,
             "DDco3.sd" = DDco3.sd,
             "mgca_pHcorr.avg" = mgca_pHcorr.avg,
             "mgca_pHcorr.sd" = mgca_pHcorr.sd,
             "d18O_pHcorr.avg" = d18O_pHcorr.avg,
             "d18O_pHcorr.sd" = d18O_pHcorr.sd)


############################################################################################
# Run the inversion
model.file.candidates = c(
  "singlesamplePSM.R",
  file.path("working_code", "singlesamplePSM.R"),
  file.path("SPATIAL-Lab-boron-a9c48b2", "working_code", "singlesamplePSM.R"),
  "/Users/jifang/boron-v1.1/SPATIAL-Lab-boron-a9c48b2/working_code/singlesamplePSM.R"
)
model.file = model.file.candidates[file.exists(model.file.candidates)][1]
if (is.na(model.file)) {
  stop("Could not find singlesamplePSM.R. Run from working_code, project root, or the parent folder.")
}

jout = jags.parallel(model.file = model.file, 
                     parameters.to.save = parms,
                     data = data, inits = NULL, n.chains = 9, n.iter = 800000,
                     n.burnin = 500000, n.thin = 3)

############################################################################################


