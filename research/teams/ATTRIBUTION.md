# Who made these forecasts

`forecasts.parquet` holds forecasts made for the CDC FluSight challenge by the research groups below and by the CDC itself, whose entries begin with `FluSight-`. They were read from the public [FluSight forecast hub](https://github.com/cdcepi/FluSight-forecast-hub/tree/6757d7b6ea547088133c1ee5708bcd7cc43d29d0/model-output) at commit `6757d7b`.

**What was changed.** Only weekly admission forecasts for the 50 states, DC and Puerto Rico are kept, for 10, 17 and 24 days ahead, on the dates used in this study. Of the submitted quantiles, five are kept: 2.5%, 25%, 50%, 75% and 97.5%. The values were not edited. Two entries without a stated license were left out.

Each entry keeps the license its authors chose. Rows from entries marked CC BY-SA stay under CC BY-SA. The groups did not review or endorse this project.

| Entry | Team | Model | License |
| --- | --- | --- | --- |
| ACCIDDA-Chromantis | Atlantic Coast Center for Infectious Disease Dynamics and Analytics | Chromantis | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| ACCIDDA-insightcast | ACCIDDA | insight.cast.flu | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| BFrimpong-baseline | Bernard Frimpong (independent) | Flat log-scale baseline | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| BFrimpong-sirs | Bernard Frimpong (independent) | SIRS with susceptible depletion | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| BFrimpong-sirs_hol | Bernard Frimpong (independent) | SIRS with school-holiday transmission and post-break rebound | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| BFrimpong-trend | Bernard Frimpong (independent) | Damped log-linear growth | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| BYFlu-STMGGP | BYFlu | Spatio-temporal Multi-group Gaussian Process | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CADPH-FluCAT_Ensemble | California Department of Public Health | FluCAT Ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CADPH-FluCAT_HJudge_BU | California Department of Public Health | FluCAT Human Judgment Bottom Up | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CADPH-FluCAT_HJudge_TD | California Department of Public Health | FluCAT Human Judgment Top Down | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CCC_and_Tom-ARX23 | CCC and Tom | Average of ARX23, selected-input quantile ARs and a fine-tuned Chronos-2 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CEPH-Rtrend_fluH | CEPH Lab at Indiana University | Rtrend FluH | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CFA-PyRenew_H | Center for Forecasting and Outbreak Analytics (CDC/CFA) | PyRenew-H | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CFA-PyRenew_HE | Center for Forecasting and Outbreak Analytics (CDC/CFA) | PyRenew-HE | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CFA_Pyrenew-Pyrenew_HE_Flu | Center for Forecasting and Outbreak Analytics (CFA/CDC) Pyrenew team | Pyrenew_Hospital_Admissions_ED_Visits_Influenza | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CFA_Pyrenew-Pyrenew_H_Flu | Center for Forecasting and Outbreak Analytics (CFA/CDC) Pyrenew team | Pyrenew_Hospital_Admissions_Influenza | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CMU-TimeSeries | Carnegie Mellon Delphi Group | AR ensemble with auxiliary data | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CMU-TimeSeries_Cal | Carnegie Mellon Delphi Group | AR ensemble with auxiliary data, online-calibrated | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CMU-climate_baseline | Carnegie Mellon Delphi Group | climatological baseline | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CU-ARNB_Net | Columbia University/University of Haifa | Anchored Residual Negative Binomial Neural Network | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CU-STS_Residual | Columbia University | STS-Residual corrected multi-model ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CU-STS_base | Columbia University | Uncorrected base ensemble of CU-STS_Residual | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CU-ensemble | Columbia University | Ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Cornell_JHU-SCARCHhierarSIR | Cornell_JHU | SCARCHhierarSIR | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| Cornell_JHU-hierarchSIR | Cornell_JHU | hierarchSIR | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| DMAPRIME-DLM | CPHMR, Clemson University | Dynamic Linear Regression | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| DMAPRIME-HYB | CPHMR, Clemson University | Hybrid CNN-LSTM | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| DMAPRIME-QR | CPHMR, Clemson University | Gradient-Boosted Quantile Regression | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Emory-EpiRSI | Emory University Melody Lab | EpiRSI recursive self-improvement forecaster | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Epistorm-Ensemble_Flu | Epistorm: Center for Advanced Epidemic Analytics and Predictive Modeling Technology | Epistorm Ensemble Flu Hospitalization Forecast | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| FluSight-HJudge_ensemble | FluSight-judge_ensemble | Ensemble models using selected FluSight forecast submissions | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| FluSight-baseline | FluSight-baseline | Baseline model using reported weekly admissions | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| FluSight-ensemble | FluSight-ensemble | Ensemble models using FluSight forecast submissions | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| FluSight-lop_norm | FluSight-lop_norm | Linear opinion pool ensemble of FluSight forecast submissions | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| FluSight-trained_mean | FluSight-trained_mean | Ensemble models using 6 weeks of FluSight forecast submissions | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| FluSight-trained_med | FluSight-trained_med | Ensemble models using 6 weeks of FluSight forecast submissions | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| FluTurists-ensemble | FluTurists | Rolling-weighted ensemble of autoregression, LightGBM quantiles, and a temporal fusion transformer | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| FluTurists-gbqr | FluTurists | LightGBM quantile regression with ED-visit features | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| GT_Influencers-ensemble | Georgia Tech VIP Responsible AI - Influencers | Influencers ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Gatech-ensemble_point | Gatech-ISYE-TS | Ensemble of Statistical and ML Time Series Point Estimates | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Gatech-ensemble_prob | Gatech-ISYE-TS | Ensemble of Attention-based Time Series Probabilistic Forecasts | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Gatech-ensemble_stat | Gatech-ISYE-TS | Ensemble of Statistical Learning Time Series Models | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Google_SAI-FluEns | Google Science AI | FluEnsemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| HallAI-FluTrend | HallAI | HallAI damped-trend analog forecast | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| ISU_NiemiLab-GPE | ISU_NiemiLab | Gibbs posterior optimal linear pool ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| JHUAPL-DMD | Johns Hopkins University Applied Physics Laboratory | Dynamic mode decomposition | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| JHUAPL-Morris | Johns Hopkins University Applied Physics Laboratory | Morris | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| JHU_CSSE-CSSE_Ensemble | The Center for Systems Science and Engineering at Johns Hopkins University | CSSE Ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| LUcompUncertLab-chimera | LUcompUncertLab | chimera | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| LUcompUncertLab-puca | LUcompUncertLab | puca | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| LosAlamos-DoSiDo | Los Alamos National Lab | Synthetic method of analogues for emerging infectious disease forecasting | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| LosAlamos-ThinMint | Los Alamos National Lab | Transformer-based forecasting | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| LosAlamos_NAU-CModel_Flu | Los Alamos National Lab and Northern Arizona University | Compartmental Model with Bayesian Inference | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MDPredict-SIRS | Maryland Predict | modified susceptible-infectious-recovered-susceptible model | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MIGHTE-Base | MIGHTE | Distributional LightGBM | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MIGHTE-Joint | MIGHTE | Joint time series ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MIGHTE-Linear | MIGHTE | Partially pooled autoregression | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MIGHTE-Nsemble | MIGHTE | Fixed equal-weight time series ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MOBS-EpyStrain_Flu | MOBS Lab at Northeastern University | Epydemix Flu Forecasting Model | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| MOBS-GLEAM_FLUH | MOBS Lab at Northeastern University | GLEAM Flu Forecasting Model | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| MOBS-GLEAM_NCB_FLUH | MOBS Lab at Northeastern University | GLEAM Flu Neural Contextual Bandit Forecasting Model | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| MOBS-GLEAM_PONG | MOBS Lab at Northeastern University | GLEAM Flu Pong Model | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| MOBS-GLEAM_RL_FLUH | MOBS Lab at Northeastern University | GLEAM Flu Reinforcement Learning Forecasting Model | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| MetroCast-ensemble | MetroCast | Ensemble models using flu-metrocast forecast submissions | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NAU-ABERT | NAU | ABERT | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NAU-FourCAT | NAU | Fourier Calendar Aware Transformer | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NAU-epymorph | Northern Arizona University | epymorph compartmental model | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NAU-vulPES | NAU | vulPES | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NAU_PyBNF-GroundHogCGR | Northern Arizona University and Los Alamos National Lab | Groundhog: calendar-conditional growth ratios | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NAU_PyBNF-OracleSIHRS | Northern Arizona University and Los Alamos National Lab | Oracle SIHRS | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NDP-v1 | NDP (Nicolás Díaz Pareja) | NDP statistical model | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NEU_ISI-AdaptiveEnsemble | MOBS Lab at Northeastern University and ISI Foundation | Adaptive Ensemble | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| NEU_ISI-FluBcast | MOBS Lab at Northeastern University and ISI Foundation | Flu Behavioural Model | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| NIH-Flu_ARIMA | Fogarty International Center, NIH | ARIMA model with flu-related covariates | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NU-EMBERS | Branching Process Collective at Northeastern University | EMBERS-FLU: Ensemble of Moments from Branching-processes for Epidemic Real-time State-estimation | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NU-FLARE | Northeastern University | TS-FLARE: ARIMA model with flu-related covariates | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| NU-PGF_FLUH | Branching process collective at Northeastern University | PGF influenza forecasting model | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| OHTJHU-BM | One Health Trust - Johns Hopkins University | Timeseries Foundation Model Ensemble (bare minimum) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| OHTJHU-FLUFFHEAD | One Health Trust - Johns Hopkins University | FLUFFHEAD: FLU Forecasting Framework for Heterogeneous Edge-Activated Dynamics | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| OHT_JHU-nbxd | One Health Trust and Johns Hopkins University | NBEATS exogenous covariate decoder | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Ozgen-GBQR | Ozgen | Gradient-boosted quantile regression | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| PLANET_NEU-ClaudeScience | PLANET_NEU | AI-generated Gradient-boosted quantile regression ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| PSI-PROF | Predictive Science Inc. | Package for Respiratory Disease Open-source Forecasting | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| PSI-PROF_MOA | Predictive Science Inc. | Package for Respiratory Disease Open-source Forecasting - Method of Analogs version | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| PSI-PROF_beta | Predictive Science Inc. | Package for Respiratory Disease Open-source Forecasting (beta version) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Schnitzels-stack5 | Schnitzels | Average of five pooled quantile forecasters | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Sentinel-Ens | Sentinel | Sentinel ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| SigSci-TSENS | Signature Science | Time Series Ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Stevens-ILIForecast | Stevens Institute of Technology | Stevens ILIForecast | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UGA_CEID-Walk | UGA Center for the Ecology of Infectious Diseases (CEID) | UGA_CEID_Walk | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UGA_CEID-auto_AVG_LB | UGA Center for the Ecology of Infectious Diseases (CEID) | UGA_CEID_auto_AVG_LB | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UGA_flucast-Copycat | UGA_flucast | Copycat | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UGA_flucast-INFLAenza | UGA_flucast | INFLAenza | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UGA_flucast-Scenariocast | UGA_flucast | Scenariocast | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UGuelph-CompositeCurve | University of Guelph Dynamics Training Lab | Composite Curve | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UI_CompEpi-EpiGen | UI_CompEpi | EpiGen | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UM-DeepOutbreak | University of Michigan, Computer Science and Engineering | DeepOutbreak | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UMass-AR2 | UMass-Amherst | AR(2) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UMass-axial_r2 | UMass-Amherst | Axial transformer r2 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UMass-flusion | UMass-Amherst | Ensemble of time series models | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UMass-trends_ensemble | UMass-Amherst | Ensemble of baseline models with trends | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UNC_IDD-InfluPaint | UNC Infectious Disease Dynamics | InfluPaint | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| UVAFluX-CESGCN | UVAFluX | CESGCN: Causality-Encoded Spatiotemporal Graph Convolution Network for Real-Time Disease Forecasting | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UVAFluX-Ensemble | UVAFluX | Ensemble | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UVAFluX-FS_OptimWISE | UVAFluX | FluSight_OptimWISE: ensemble forecasting model that learns optimal weights for combining probabilistic forecasts from FluSight hub  models by minimizing a regularized Weighted Interval Score (WIS). | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UVAFluX-OptimWISE | UVAFluX | OptimWISE: ensemble forecasting model that learns optimal weights for combining probabilistic forecasts from multiple models by minimizing a regularized Weighted Interval Score (WIS). | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| VTSanghani-PRIME | VTSanghani | PRIME | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Xi_lab-Agents | Complex Intelligence Lab | Ensemble of AI forecasting agents | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Xi_lab-GLEAM_AI | Complex Intelligence Lab | GLEAM-AI | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Xi_lab-GLEAM_AI_hybrid | Complex Intelligence Lab | GLEAM-AI hybrid | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| docxology-panelqr | docxology | docxology panelqr | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| fjordhest-ensemble | Fjordhest | fjordhest-ensemble | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| influcast-peak_gbm | Georgia Tech Influcast | Peak-Aware LightGBM Influenza Hospitalization Forecast | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| reasonspire-lagQR | reasonspire research | Lagged quantile regression | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
