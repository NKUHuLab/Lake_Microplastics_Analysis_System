# Ingestion models and sensitivity analyses for Fig. 4f and Extended Data Fig. 5.

suppressPackageStartupMessages({
  library(tidyverse)
  library(glmmTMB)
  library(broom.mixed)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L || args[1] %in% c("--help", "-h")) {
  cat("Usage: Rscript code/05_species_exposure_biota/biota_zinb_glmm.R <Zenodo-data-dir> [output-dir]\n")
  quit(save = "no", status = if (length(args) == 0L) 2L else 0L)
}
data_dir <- normalizePath(args[1], winslash = "/", mustWork = TRUE)
input_csv <- file.path(data_dir, "synthesis", "freshwater_biota_modeling_input.csv")
trait_csv <- file.path(data_dir, "module_inputs", "freshwater_biota_trait_metadata.csv")
out_dir <- if (length(args) >= 2L) args[2] else "outputs/biota_ingestion"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

set.seed(20260621)

classify_method <- function(x) {
  case_when(
    str_detect(x, regex("KOH", ignore_case = TRUE)) ~ "KOH",
    str_detect(x, regex("H[2\u2082]O[2\u2082]|hydrogen peroxide", ignore_case = TRUE)) ~ "H2O2",
    str_detect(x, regex("Enzymatic|SDS|proteinase", ignore_case = TRUE)) ~ "Enzymatic",
    str_detect(x, regex("Sieving|visual sorting", ignore_case = TRUE)) ~ "Physical",
    TRUE ~ "Other"
  )
}

classify_tissue <- function(x) {
  case_when(
    str_detect(x, regex("gill", ignore_case = TRUE)) & str_detect(x, regex("GIT|gut|gastro", ignore_case = TRUE)) ~ "GIT + gills",
    str_detect(x, regex("gill", ignore_case = TRUE)) ~ "Gills",
    str_detect(x, regex("whole", ignore_case = TRUE)) ~ "Whole body",
    str_detect(x, regex("GIT|gut|gastro|stomach|intestine", ignore_case = TRUE)) ~ "GIT",
    TRUE ~ "Other tissue"
  )
}

fit_zinb <- function(dat, response_col, rhs, label, zi = TRUE) {
  sub <- dat %>%
    filter(!is.na(.data[[response_col]]), .data[[response_col]] >= 0) %>%
    mutate(Yc = round(.data[[response_col]] * 1000))
  fml <- as.formula(paste("Yc ~", rhs))
  mod <- tryCatch(
    glmmTMB(fml, ziformula = if (zi) ~1 else ~0, family = nbinom2(link = "log"), data = sub),
    error = function(e) NULL
  )
  if (is.null(mod) && zi) {
    mod <- tryCatch(glmmTMB(fml, family = nbinom2(link = "log"), data = sub), error = function(e) NULL)
  }
  if (is.null(mod)) {
    return(tibble(model = label, n = nrow(sub), term = "TL_s", estimate = NA_real_, std.error = NA_real_, p.value = NA_real_))
  }
  broom.mixed::tidy(mod, effects = "fixed", conf.int = TRUE) %>%
    filter(term %in% c("Pred_s", "TL_s")) %>%
    mutate(model = label, n = nrow(sub)) %>%
    select(model, n, term, estimate, std.error, conf.low, conf.high, p.value)
}

raw <- read_csv(input_csv, show_col_types = FALSE)
stopifnot(nrow(raw) == 120L)

dat <- raw %>%
  rename(
    MP_g = Measured_Abundance_g,
    MP_ind = Measured_Abundance_ind,
    TL = Trophic_level,
    Pred_MP = Predicted_Lake_MP,
    Habitat = `Habitat dependency`
  ) %>%
  mutate(
    Method = classify_method(Separation_Method),
    TL_uncertainty = if_else(
      Family %in% c("Accipitridae", "Cathartidae", "Strigidae", "Phalacrocoracidae", "Pandionidae") |
        str_detect(Species_or_Sample_Type, regex("Phalacrocorax|Accipiter|Buteo|Cathartes|Coragyps|Pandion|Megascops|Strix|cormorant", ignore_case = TRUE)) |
        str_detect(Reference, regex("bird|cormorant|raptor", ignore_case = TRUE)),
      0.40, 0.20
    ),
    Method_Model = factor(if_else(Method %in% c("KOH", "H2O2"), Method, "Minor methods")),
    Detection_s = as.numeric(scale(log10(Target_Size_Lower_Limit_um + 1))),
    Tissue_Group = classify_tissue(Tissue_Analyzed),
    Origin = factor(Origin),
    Habitat = factor(Habitat),
    Study = factor(Reference),
    Pred_s = as.numeric(scale(log1p(Pred_MP))),
    TL_s = as.numeric(scale(TL))
  )

base_rhs <- "Pred_s + TL_s + Origin + Habitat + (1 | Study)"

results <- bind_rows(
  fit_zinb(dat, "MP_g", base_rhs, "Primary mass-normalized (items/g)"),
  fit_zinb(dat, "MP_ind", base_rhs, "Individual-normalized (items/ind)"),
  fit_zinb(dat, "MP_g", "Pred_s + TL_s + Origin + Habitat + Method_Model + (1 | Study)", "Method-adjusted"),
  fit_zinb(dat, "MP_g", "Pred_s + TL_s + Origin + Habitat + Detection_s + (1 | Study)", "Lower-size-cutoff adjusted"),
  fit_zinb(dat, "MP_g", "Pred_s + TL_s + Origin + Habitat + Tissue_Group + (1 | Study)", "Tissue-adjusted"),
  fit_zinb(filter(dat, Method == "KOH"), "MP_g", base_rhs, "KOH subset"),
  fit_zinb(filter(dat, Method == "H2O2"), "MP_g", base_rhs, "H2O2 subset"),
  fit_zinb(filter(dat, Method %in% c("KOH", "H2O2")), "MP_g", base_rhs, "Dominant methods (KOH + H2O2)")
)

for (thr in c(2L, 3L, 4L)) {
  keep_fam <- dat %>% count(Family) %>% filter(n >= thr) %>% pull(Family)
  results <- bind_rows(
    results,
    fit_zinb(filter(dat, Family %in% keep_fam), "MP_g", base_rhs, paste0("Families with n >= ", thr))
  )
}

if (file.exists(trait_csv)) {
  traits <- read_csv(trait_csv, show_col_types = FALSE)
  guild_levels <- c("Generalist/variable", "Herbivore/browser", "Planktivore", "Macrofauna predator")
  fish_idx <- which(raw$Species_or_Sample_Type %in% traits$Original_Label)
  stopifnot(length(fish_idx) == nrow(traits), all(raw$Species_or_Sample_Type[fish_idx] == traits$Original_Label))
  fish_df <- dat[fish_idx, ] %>%
    mutate(
      Max_Length_cm = traits$Max_Length_cm,
      Feeding_Guild = traits$Feeding_Guild
    ) %>%
    filter(!is.na(Max_Length_cm), Max_Length_cm > 0, Feeding_Guild %in% guild_levels) %>%
    mutate(
      Study = droplevels(Study),
      Origin = droplevels(Origin),
      Habitat = droplevels(Habitat),
      Feeding_Guild = factor(Feeding_Guild, levels = guild_levels),
      Pred_s = as.numeric(scale(log1p(Pred_MP))),
      TL_s = as.numeric(scale(TL)),
      Size_s = as.numeric(scale(log(Max_Length_cm)))
    )
  results <- bind_rows(
    results,
    fit_zinb(fish_df, "MP_g", base_rhs, "Fish trait-complete baseline"),
    fit_zinb(fish_df, "MP_g", "Pred_s + TL_s + Size_s + Origin + Habitat + (1 | Study)", "Body-size adjusted"),
    fit_zinb(fish_df, "MP_g", "Pred_s + TL_s + Feeding_Guild + Origin + Habitat + (1 | Study)", "Feeding-guild adjusted"),
    fit_zinb(fish_df, "MP_g", "Pred_s + TL_s + Size_s + Feeding_Guild + Origin + Habitat + (1 | Study)", "Body-size + feeding-guild adjusted"),
    fit_zinb(fish_df, "MP_ind", "Pred_s + TL_s + Size_s + Feeding_Guild + Origin + Habitat + (1 | Study)", "Items/ind + body-size + feeding-guild")
  )
}

write_csv(results, file.path(out_dir, "biota_zinb_sensitivity_results.csv"))
print(results, n = 40)

# Leave-one-study-out analysis (Supplementary Table 15).
study_levels <- levels(dat$Study)
loso_rows <- map_dfr(study_levels, function(st) {
  sub <- dat %>%
    filter(Study != st) %>%
    mutate(
      Study = droplevels(Study),
      Origin = droplevels(Origin),
      Habitat = droplevels(Habitat)
    )
  fit_zinb(sub, "MP_g", base_rhs, paste0("Drop: ", st)) %>%
    filter(term == "TL_s") %>%
    mutate(
      dropped_study = st,
      removed_n = sum(dat$Study == st),
      kept_n = nrow(sub),
      kept_studies = n_distinct(sub$Study)
    ) %>%
    select(dropped_study, removed_n, kept_n, kept_studies, estimate, std.error, conf.low, conf.high, p.value)
})
write_csv(loso_rows, file.path(out_dir, "biota_loso_24_studies.csv"))

# Within-study permutation test (Supplementary Table 15).
run_within_study_perm <- function(df, response_col, metric_label, n_perm = 999L) {
  center_within_study <- function(x) x - ave(x, df$Study, FUN = mean)
  slope <- function(x, y) sum(x * y) / sum(x^2)
  y <- center_within_study(log10(df[[response_col]] + 1))
  obs_beta <- slope(center_within_study(df$TL), y)

  study_groups <- split(seq_len(nrow(df)), df$Study)
  null_betas <- replicate(n_perm, {
    tl_perm <- df$TL
    for (idx in study_groups) {
      tl_perm[idx] <- sample(df$TL[idx], length(idx), replace = FALSE)
    }
    slope(center_within_study(tl_perm), y)
  })
  summary_tbl <- tibble(
    Metric = metric_label,
    Observed = obs_beta,
    P_less = (sum(null_betas <= obs_beta) + 1) / (n_perm + 1),
    P_two = (sum(abs(null_betas) >= abs(obs_beta)) + 1) / (n_perm + 1),
    Null_low = unname(quantile(null_betas, 0.025)),
    Null_mid = unname(quantile(null_betas, 0.500)),
    Null_high = unname(quantile(null_betas, 0.975))
  )
  list(summary = summary_tbl, null = tibble(Metric = metric_label, Null = null_betas))
}

# Include single-record studies to preserve the archived order of random draws.
set.seed(20260625)
perm_g <- run_within_study_perm(dat, "MP_g", "items/g")
perm_ind <- run_within_study_perm(dat, "MP_ind", "items/ind")
write_csv(bind_rows(perm_g$summary, perm_ind$summary), file.path(out_dir, "biota_permutation_summary.csv"))
write_csv(bind_rows(perm_g$null, perm_ind$null), file.path(out_dir, "biota_permutation_null.csv"))

# Trophic-level perturbations (Supplementary Table 16).
run_tl_perturbation <- function(df, half_width, scenario_label, n_rep = 50L) {
  map_dfr(seq_len(n_rep), function(iter) {
    pert_df <- df %>%
      mutate(
        TL_pert = pmax(1, pmin(5, TL + runif(n(), -half_width, half_width))),
        TL_s = as.numeric(scale(TL_pert))
      )
    fit_zinb(pert_df, "MP_g", base_rhs, scenario_label) %>%
      filter(term == "TL_s") %>%
      mutate(Scenario = scenario_label, Iteration = iter) %>%
      select(Scenario, Iteration, n, estimate, std.error, conf.low, conf.high, p.value)
  })
}

tl_draws <- bind_rows(
  run_tl_perturbation(dat, 0.10, "Uniform +/-0.10"),
  run_tl_perturbation(dat, 0.20, "Uniform +/-0.20"),
  run_tl_perturbation(dat, dat$TL_uncertainty, "Source-specific (+/-0.20 fish, +/-0.40 birds)")
)
tl_summary <- tl_draws %>%
  group_by(Scenario) %>%
  summarise(
    Fits = sum(!is.na(estimate)),
    Mean_beta = mean(estimate, na.rm = TRUE),
    SD_beta = sd(estimate, na.rm = TRUE),
    Min_beta = min(estimate, na.rm = TRUE),
    Max_beta = max(estimate, na.rm = TRUE),
    Median_p = median(p.value, na.rm = TRUE),
    Median_beta = median(estimate, na.rm = TRUE),
    Q25 = quantile(estimate, 0.25, na.rm = TRUE),
    Q75 = quantile(estimate, 0.75, na.rm = TRUE),
    Q025 = quantile(estimate, 0.025, na.rm = TRUE),
    Q975 = quantile(estimate, 0.975, na.rm = TRUE),
    Pr_negative = mean(estimate < 0, na.rm = TRUE),
    Pr_sig = mean(p.value < 0.05, na.rm = TRUE),
    .groups = "drop"
  )
write_csv(tl_draws, file.path(out_dir, "biota_tl_uncertainty_draws.csv"))
write_csv(tl_summary, file.path(out_dir, "biota_tl_uncertainty_summary.csv"))
