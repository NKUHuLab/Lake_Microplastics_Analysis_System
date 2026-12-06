# Country-level FAO inland aquaculture and capture fishery breakpoint analysis (Fig. 3A-B).

suppressPackageStartupMessages({
  library(tidyverse)
  library(segmented)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L || args[1] %in% c("--help", "-h")) {
  cat("Usage: Rscript code/04_fishery_association/fishery_breakpoint_analysis.R <Zenodo-data-dir> [output-dir]\n")
  quit(save = "no", status = if (length(args) == 0L) 2L else 0L)
}
data_dir <- normalizePath(args[1], winslash = "/", mustWork = TRUE)
input_csv <- file.path(data_dir, "module_inputs", "fao_country_fishery_163.csv")
out_dir <- if (length(args) >= 2L) args[2] else "outputs/fishery_association"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

raw <- read_csv(input_csv, show_col_types = FALSE)

dat <- raw %>%
  mutate(
    Total_Fishery = Total_Inland_Aquaculture + Total_Inland_Capture,
    Aqua_Intensity = Total_Inland_Aquaculture / Lake_area,
    Capt_Intensity = Total_Inland_Capture / Lake_area,
    log_Aqua_Intensity = log10(Aqua_Intensity + 1),
    log_Capt_Intensity = log10(Capt_Intensity + 1)
  ) %>%
  filter(
    is.finite(log_Aqua_Intensity),
    is.finite(log_Capt_Intensity),
    is.finite(log_Mean_MP_Prediction),
    is.finite(log_Total_Inland_Aquaculture),
    is.finite(log_Total_Inland_Capture)
  )

fit_sector <- function(df, x_col, y_col, n_psi, label) {
  fml <- as.formula(paste(y_col, "~", x_col))
  lm_fit <- lm(fml, data = df)
  sm <- summary(lm_fit)
  loess_fit <- loess(fml, data = df, span = 0.75)
  y_obs <- df[[y_col]]
  pseudo_r2 <- 1 - sum(resid(loess_fit)^2) / sum((y_obs - mean(y_obs))^2)

  seg_df <- data.frame(x = df[[x_col]], y = y_obs)
  set.seed(42)
  seg_fit <- tryCatch(segmented(lm(y ~ x, data = seg_df), seg.Z = ~x, npsi = n_psi), error = function(e) NULL)
  bps <- if (!is.null(seg_fit) && length(seg_fit$psi) > 0) paste(round(seg_fit$psi[, "Est."], 4), collapse = "; ") else NA_character_

  tibble(
    sector = label,
    n_countries = nrow(df),
    ols_slope = unname(coef(lm_fit)[2]),
    ols_intercept = unname(coef(lm_fit)[1]),
    ols_r2 = sm$r.squared,
    ols_p = pf(sm$fstatistic[1], sm$fstatistic[2], sm$fstatistic[3], lower.tail = FALSE),
    loess_pseudo_r2 = pseudo_r2,
    breakpoints_log10 = bps
  )
}

summary_tbl <- bind_rows(
  fit_sector(dat, "log_Aqua_Intensity", "log_Mean_MP_Prediction", 1, "Inland aquaculture"),
  fit_sector(dat, "log_Capt_Intensity", "log_Mean_MP_Prediction", 2, "Inland capture")
)

write_csv(summary_tbl, file.path(out_dir, "country_fishery_breakpoint_summary.csv"))
print(summary_tbl)
