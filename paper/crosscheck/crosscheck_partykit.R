# Fits partykit::ctree on the data sets written by crosscheck_partykit.py and records,
# for every split in pre-order, the variable and the two child sizes.
suppressMessages(library(partykit))
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("--file=", "", args[grep("--file=", args)]))
if (length(here) == 0) here <- "crosscheck"
cat("partykit", as.character(packageVersion("partykit")), "\n")
ctl <- ctree_control(testtype = "Bonferroni", mincriterion = 0.95, minsplit = 20, minbucket = 7,
                     maxdepth = 3, maxsurrogate = 0)
structure_of <- function(tr) {
  out <- character(0); vn <- names(tr$data); fitted <- predict(tr, type = "node")
  rec <- function(node) {
    if (!is.terminal(node)) {
      v <- vn[split_node(node)$varid]; kids <- kids_node(node)
      ids_l <- nodeids(tr, from = id_node(kids[[1]]), terminal = TRUE)
      ids_r <- nodeids(tr, from = id_node(kids[[2]]), terminal = TRUE)
      out <<- c(out, sprintf("%s|%d|%d", v, sum(fitted %in% ids_l), sum(fitted %in% ids_r)))
      rec(kids[[1]]); rec(kids[[2]])
    }
  }
  rec(node_party(tr)); paste(out, collapse = ";")
}
res <- data.frame(name = character(0), structure = character(0))
for (kind in c("bin", "num")) for (s in 0:19) {
  d <- read.csv(file.path(here, "data", sprintf("%s_%d.csv", kind, s))); d$y <- factor(d$y)
  tr <- ctree(y ~ ., data = d, control = ctl)
  res <- rbind(res, data.frame(name = sprintf("%s_%d", kind, s), structure = structure_of(tr)))
}
write.csv(res, file.path(here, "partykit_structure.csv"), row.names = FALSE)
cat("trees fitted:", nrow(res), "\n")
