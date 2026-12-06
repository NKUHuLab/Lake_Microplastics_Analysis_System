# Primary ingestion models for Fig. 4f and Extended Data Fig. 5.

suppressPackageStartupMessages({
  library(tidyverse)
  library(glmmTMB)
  library(broom.mixed)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L || args[1] %in% c("--help", "-h")) {
  cat("Usage: Rscript demo/run_biota_demo.R <Zenodo-data-dir> [output-dir]\n")
  quit(save = "no", status = if (length(args) == 0L) 2L else 0L)
}
data_dir <- normalizePath(args[1], winslash = "/", mustWork = TRUE)
input_csv <- file.path(data_dir, "synthesis", "freshwater_biota_modeling_input.csv")
out_dir <- if (length(args) >= 2L) args[2] else "demo_outputs"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

dat <- read_csv(input_csv, show_col_types = FALSE) %>%
  rename(
    MP_g = Measured_Abundance_g,
    MP_ind = Measured_Abundance_ind,
    TL = Trophic_level,
    Pred_MP = Predicted_Lake_MP,
    Habitat = `Habitat dependency`
  ) %>%
  mutate(
    Origin = factor(Origin),
    Habitat = factor(Habitat),
    Study = factor(Reference),
    Pred_s = as.numeric(scale(log1p(Pred_MP))),
    TL_s = as.numeric(scale(TL)),
    Yc_g = round(MP_g * 1000),
    Yc_ind = round(MP_ind * 1000)
  )

fit_g <- glmmTMB(Yc_g ~ Pred_s + TL_s + Origin + Habitat + (1 | Study),
                 ziformula = ~1, family = nbinom2(link = "log"), data = dat)
fit_ind <- glmmTMB(Yc_ind ~ Pred_s + TL_s + Origin + Habitat + (1 | Study),
                   ziformula = ~1, family = nbinom2(link = "log"), data = dat)

summary_tbl <- bind_rows(
  broom.mixed::tidy(fit_g, effects = "fixed", conf.int = TRUE) %>% mutate(response = "items/g"),
  broom.mixed::tidy(fit_ind, effects = "fixed", conf.int = TRUE) %>% mutate(response = "items/ind")
) %>%
  filter(term %in% c("Pred_s", "TL_s")) %>%
  select(response, term, estimate, std.error, conf.low, conf.high, p.value)

write_csv(summary_tbl, file.path(out_dir, "demo_biota_zinb_primary.csv"))
print(summary_tbl)
