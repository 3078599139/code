##### 随机森林调优专用代码（二分类优化版）######
# 安装必要包（如果未安装）
if (!require("RColorBrewer")) install.packages("RColorBrewer")

library(caret)
library(randomForest)
library(pROC)
library(ggplot2)
library(doParallel)
library(readxl)
library(openxlsx)
library(dplyr)
library(RColorBrewer)

# 读取数据
train <- read_excel(file.choose())

# 提取第9列作为Y，第10-30列作为特征（共21个特征），正确处理分类变量
extract_features_target <- function(data) {
  Y <- as.factor(data[[9]])  # 二分类变量转为因子
  features <- data[, 10:30]  # 提取第10-30列，共21个特征
  
  # 将第10列（三分类变量：0,1,2）转为因子
  features[[1]] <- as.factor(features[[1]])
  
  # 将第11列（二分类变量：0,1）转为因子
  features[[2]] <- as.factor(features[[2]])
  
  # 合并Y和features
  dataset <- cbind(Y, features)
  colnames(dataset)[1] <- "Y"
  
  return(dataset)
}

# 提取数据
train_data <- extract_features_target(train)

# 显示数据结构
cat("数据结构：\n")
cat("样本数：", nrow(train_data), "\n")
cat("变量数：", ncol(train_data), "\n")
cat("Y变量分布：\n")
print(table(train_data$Y))
cat("第10列（分类变量）分布：\n")
print(table(train_data[[2]]))
cat("第11列（分类变量）分布：\n")
print(table(train_data[[3]]))

# 确保Y是二分类
if (length(levels(train_data$Y)) != 2) {
  stop("Y必须是二分类变量（只有两个类别）")
}

# 参数设置（8个mtry值）
mtry_values <- c(2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15)  # 更多mtry值，最大为特征数
ntree_max <- 1000  # 最大树数量
results <- list()

# 训练模型并记录OOB误差
for (i in 1:length(mtry_values)) {
  mtry <- mtry_values[i]
  set.seed(123)  # 确保可重复性
  
  cat(sprintf("训练模型 %d/%d: mtry = %d\n", i, length(mtry_values), mtry))
  
  # 训练随机森林模型（分类任务）
  model <- randomForest(
    Y ~ .,
    data = train_data,
    mtry = mtry,
    ntree = ntree_max,
    importance = TRUE,
    keep.forest = TRUE
  )
  
  # 对于分类任务，提取OOB误差率（第一列是整体错误率）
  # model$err.rate是一个矩阵，列：OOB误差率，类别1错误率，类别2错误率...
  results[[as.character(mtry)]] <- model$err.rate[, 1]
}

# 显示调参结果（OOB误差率）
cat("\n模型OOB误差率:\n")
for (i in 1:length(mtry_values)) {
  mtry <- mtry_values[i]
  final_oob_error <- results[[as.character(mtry)]][ntree_max]
  cat(sprintf("mtry = %2d: 最终OOB误差率 = %.4f\n", mtry, final_oob_error))
}

# 创建足够的颜色
# 使用RColorBrewer包创建美观的颜色
if (!require(RColorBrewer)) {
  # 如果RColorBrewer不可用，使用基础颜色
  colors <- rainbow(length(mtry_values))
} else {
  if (length(mtry_values) <= 8) {
    colors <- brewer.pal(8, "Set2")[1:length(mtry_values)]
  } else {
    colors <- colorRampPalette(brewer.pal(8, "Set2"))(length(mtry_values))
  }
}

# 绘制误差曲线
plot(1:ntree_max, results[[1]], type = "l", col = colors[1],
     xlab = "Number of Trees (ntree)", ylab = "OOB Error Rate",
     ylim = range(unlist(results)), 
     main = "Night_随机森林调优结果（OOB误差率 vs. 树的数量）",
     lwd = 2)

# 添加其他mtry值的曲线
for (i in 2:length(mtry_values)) {
  lines(1:ntree_max, results[[i]], col = colors[i], lwd = 2)
}

# 添加图例
legend("topright", legend = paste("mtry =", mtry_values),
       col = colors, lty = 1, lwd = 2, cex = 0.7, ncol = 2)

# 找到全局最优的点（所有mtry中OOB误差率最小的点）
global_best_error <- Inf
global_best_mtry <- NULL
global_best_ntree <- NULL

for (i in 1:length(mtry_values)) {
  mtry <- mtry_values[i]
  error_curve <- results[[as.character(mtry)]]
  best_error <- min(error_curve)
  best_ntree <- which.min(error_curve)
  
  if (best_error < global_best_error) {
    global_best_error <- best_error
    global_best_mtry <- mtry
    global_best_ntree <- best_ntree
  }
}

# 标记全局最优的点
points(global_best_ntree, global_best_error, 
       col = "red", pch = 19, cex = 1.5)
text(global_best_ntree, global_best_error, 
     labels = sprintf("最优: mtry=%d, ntree=%d\nOOB=%.4f", 
                      global_best_mtry, global_best_ntree, global_best_error), 
     pos = 4, col = "red", cex = 0.8)

# 基于最终OOB误差率找到最佳mtry参数
best_mtry_index <- which.min(sapply(mtry_values, function(m) results[[as.character(m)]][ntree_max]))
best_mtry <- mtry_values[best_mtry_index]
best_error <- results[[as.character(best_mtry)]][ntree_max]

cat(sprintf("\n基于最终OOB误差率，最佳mtry参数: %d (OOB误差率 = %.4f)\n", 
            best_mtry, best_error))
cat(sprintf("全局最优: mtry = %d, ntree = %d (最小OOB误差率 = %.4f)\n",
            global_best_mtry, global_best_ntree, global_best_error))

# 训练最终模型
cat("\n训练最终随机森林模型...\n")
final_model <- randomForest(
  Y ~ .,
  data = train_data,
  mtry = global_best_mtry,
  ntree = global_best_ntree,
  importance = TRUE,
  keep.forest = TRUE
)

# 输出最终模型信息
cat("\n最终模型信息：\n")
print(final_model)

# 保存模型
model_path <- "C:/Users/田玲玲/Desktop/Model/"
if (!dir.exists(model_path)) {
  dir.create(model_path, recursive = TRUE)
}
saveRDS(final_model, paste0(model_path, "1-RF_Night_final_model.rds"))
