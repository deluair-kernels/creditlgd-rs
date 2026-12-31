args <- as.integer(commandArgs(trailingOnly=TRUE))
n <- args[1]
m <- args[2]
d <- readBin("target/stress.bin","double",3*n+m,endian="little")
loans <- d[seq_len(n)]
buffer <- d[n+seq_len(n)] - 0.08*d[2*n+seq_len(n)]
rates <- d[3*n+seq_len(m)]
replay <- function() {
    vapply(rates, function(rate) sum(pmax.int(loans*rate-buffer,0)), numeric(1))
}
pos <- which(loans>0)
idx <- pos[order(buffer[pos]/loans[pos])]
knots <- buffer[idx]/loans[idx]
pl <- c(0,cumsum(loans[idx]))
pb <- c(0,cumsum(buffer[idx]))-sum(pmax.int(-buffer[loans==0],0))
indexed <- function() {
    j <- findInterval(rates,knots,left.open=TRUE)+1L
    pmax.int(rates*pl[j]-pb[j],0)
}
for (mode in 1:2) {
    kernel <- list(replay,indexed)[[mode]]
    repeats <- c(10,10000)[mode]
    for (i in 1:12) {
        start <- proc.time()[["elapsed"]]
        for (k in seq_len(repeats)) gaps <- kernel()
        ns <- (proc.time()[["elapsed"]]-start)*1e9/repeats
        if (i>3) cat(sprintf("%.0f",ns),sprintf("%.17g",gaps),"\n")
    }
}
