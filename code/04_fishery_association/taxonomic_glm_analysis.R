# Taxon-level GLM coefficient summary and forest plot across 26 freshwater taxa (Fig. 3C-D).

suppressPackageStartupMessages({
  library(tidyverse)
  library(patchwork)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L || args[1] %in% c("--help", "-h")) {
  cat("Usage: Rscript code/04_fishery_association/taxonomic_glm_analysis.R <Zenodo-data-dir> [output-dir]\n")
  quit(save = "no", status = if (length(args) == 0L) 2L else 0L)
}
data_dir <- normalizePath(args[1], winslash = "/", mustWork = TRUE)
input_csv <- file.path(data_dir, "module_inputs", "fao_taxon_glm_26.csv")
out_dir <- if (length(args) >= 2L) args[2] else "outputs/fishery_association"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

taxa_df <- read_csv(input_csv, show_col_types = FALSE) %>%
  select(-any_of("r_squared")) %>%
  mutate(
    aqua_ci_low = aquaculture_coef - 1.96 * aquaculture_stderr,
    aqua_ci_high = aquaculture_coef + 1.96 * aquaculture_stderr,
    capt_ci_low = capture_coef - 1.96 * capture_stderr,
    capt_ci_high = capture_coef + 1.96 * capture_stderr
  ) %>%
  arrange(class, family, aquaculture_coef)

write_csv(taxa_df, file.path(out_dir, "taxon_glm_coefficients_ci.csv"))

p_aqua <- ggplot(taxa_df, aes(x = aquaculture_coef, y = reorder(species, aquaculture_coef))) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey45") +
  geom_errorbarh(aes(xmin = aqua_ci_low, xmax = aqua_ci_high), height = 0.25) +
  geom_point(aes(fill = aquaculture_pvalue < 0.05), shape = 21, size = 2.6) +
  scale_fill_manual(values = c("TRUE" = "#B24745", "FALSE" = "white"), name = "p < 0.05") +
  labs(title = "Aquaculture", x = "GLM coefficient (95% CI)", y = NULL) +
  theme_classic(base_size = 10)

p_capt <- ggplot(taxa_df, aes(x = capture_coef, y = reorder(species, aquaculture_coef))) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey45") +
  geom_errorbarh(aes(xmin = capt_ci_low, xmax = capt_ci_high), height = 0.25) +
  geom_point(aes(fill = capture_pvalue < 0.05), shape = 21, size = 2.6) +
  scale_fill_manual(values = c("TRUE" = "#3B6FB6", "FALSE" = "white"), name = "p < 0.05") +
  labs(title = "Capture fishery", x = "GLM coefficient (95% CI)", y = NULL) +
  theme_classic(base_size = 10) +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())

combined <- p_aqua + p_capt + plot_layout(guides = "collect")
ggsave(file.path(out_dir, "taxon_glm_forest.pdf"), combined, width = 9, height = 7)
cat("Saved taxon GLM summary and forest plot to:", out_dir, "\n")
