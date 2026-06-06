# 加载所有需要的包
library(randomForest)
library(xgboost)
library(lightgbm)
library(readxl)
library(writexl)
library(ggplot2)
library(caret)
library(RColorBrewer)
library(reshape2)
library(dplyr) 
library(viridis)
library(tidyr)

# ==================== 1. 数据导入与预处理 ====================
# 导入数据
train <- read_excel(file.choose())

# 提取第9列作为Y，第10-30列作为特征
Y <- train[[9]]
features_data <- train[, 10:30]

cat("数据基本信息：\n")
cat("总样本数:", nrow(train), "\n")
cat("特征数量:", ncol(features_data), "\n")
cat("Y变量分布:\n")
print(table(Y))

# ==================== 2. LightGBM模型调参 ====================
# 准备LightGBM数据
label_lgb <- as.numeric(as.factor(Y)) - 1  

# 验证标签
cat("\nLightGBM标签验证:\n")
cat("标签唯一值:", unique(label_lgb), "\n")

if (min(label_lgb) != 0 || max(label_lgb) != 1) {
  unique_vals <- unique(label_lgb)
  if (length(unique_vals) == 2) {
    label_lgb <- ifelse(label_lgb == min(unique_vals), 0, 1)
  }
}
cat("调整后标签:", unique(label_lgb), "\n")

features_matrix_lgb <- as.matrix(features_data)

# 处理缺失值
if (any(is.na(features_matrix_lgb))) {
  cat("处理特征矩阵中的缺失值...\n")
  for (col in 1:ncol(features_matrix_lgb)) {
    if (any(is.na(features_matrix_lgb[, col]))) {
      features_matrix_lgb[is.na(features_matrix_lgb[, col]), col] <- 
        mean(features_matrix_lgb[, col], na.rm = TRUE)
    }
  }
}

# 创建lgb.Dataset对象
dtrain_lgb <- lgb.Dataset(data = features_matrix_lgb, label = label_lgb)

# 设置三个核心参数的调优范围
param_grid <- expand.grid(
  learning_rate = c(0.01, 0.05, 0.1, 0.15, 0.2),
  num_leaves = c(31, 63, 127, 255),
  feature_fraction = c(0.4, 0.6, 0.8, 1.0)
)

cat("参数网格大小：", nrow(param_grid), "个组合\n")

# 为了减少计算时间，随机选择部分参数组合
set.seed(123)
if (nrow(param_grid) > 100) {
  param_grid <- param_grid[sample(1:nrow(param_grid), 100), ]
  cat("随机选择100个参数组合进行测试\n")
}

# 存储结果的向量
lgb_results <- data.frame()

# 创建进度条
pb <- txtProgressBar(min = 0, max = nrow(param_grid), style = 3)

# 遍历参数网格
for (i in 1:nrow(param_grid)) {
  setTxtProgressBar(pb, i)
  
  params <- list(
    objective = "binary",
    metric = "binary_logloss",
    learning_rate = param_grid$learning_rate[i],
    num_leaves = param_grid$num_leaves[i],
    feature_fraction = param_grid$feature_fraction[i],
    verbose = -1,
    seed = 123
  )
  
  # 使用交叉验证
  cv_result <- lgb.cv(
    params = params,
    data = dtrain_lgb,
    nrounds = 200,
    nfold = 5,
    early_stopping_rounds = 20,
    eval_freq = 100
  )
  
  # 获取最佳迭代和对应的Logloss
  best_iter <- cv_result$best_iter
  best_logloss <- cv_result$best_score
  
  # 存储结果
  lgb_results <- rbind(lgb_results, data.frame(
    learning_rate = param_grid$learning_rate[i],
    num_leaves = param_grid$num_leaves[i],
    feature_fraction = param_grid$feature_fraction[i],
    logloss = best_logloss,
    best_iter = best_iter
  ))
}
close(pb)

# 按logloss排序
lgb_results <- lgb_results[order(lgb_results$logloss), ]

# 输出最优参数
optimal_lgb_params <- lgb_results[which.min(lgb_results$logloss), ]
cat("\nLightGBM最优参数组合：\n")
cat("learning_rate =", optimal_lgb_params$learning_rate, "\n")
cat("num_leaves =", optimal_lgb_params$num_leaves, "\n")
cat("feature_fraction =", optimal_lgb_params$feature_fraction, "\n")
cat("最佳logloss =", round(optimal_lgb_params$logloss, 4), "\n")
cat("最佳实际迭代次数 =", optimal_lgb_params$best_iter, "\n")

# 绘制热图
heatmap_lgb_data <- lgb_results %>%
  group_by(learning_rate, num_leaves, feature_fraction) %>%
  summarise(mean_logloss = mean(logloss), .groups = 'drop') %>%
  mutate(
    learning_rate = factor(learning_rate, levels = sort(unique(learning_rate))),
    num_leaves = factor(num_leaves, levels = sort(unique(num_leaves), decreasing = TRUE)),
    feature_fraction = factor(feature_fraction, levels = sort(unique(feature_fraction)))
  )

p3 <- ggplot(heatmap_lgb_data, 
             aes(x = learning_rate, 
                 y = num_leaves, 
                 fill = mean_logloss)) +
  geom_tile(color = "white", size = 0.8) +
  geom_text(aes(label = round(mean_logloss, 4)), 
            color = "black", size = 3, fontface = "plain") +
  scale_fill_gradient(low = "#2E8B57", high = "#DC143C", name = "LogLoss") +
  facet_wrap(~feature_fraction, nrow = 1, 
             labeller = labeller(feature_fraction = ~paste("feature_fraction =", .x))) +
  labs(
    title = "Night_LightGBM参数调优热图",
    x = "Learning Rate",
    y = "Number of Leaves"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 16),
    plot.subtitle = element_text(hjust = 0.5, size = 12),
    strip.text = element_text(size = 11, face = "bold", color = "black"),
    strip.background = element_rect(fill = "#F5F5F5", color = "white"),
    axis.title.x = element_text(size = 12, face = "bold", margin = margin(t = 10)),
    axis.title.y = element_text(size = 12, face = "bold", margin = margin(r = 10)),
    axis.text = element_text(size = 10),
    panel.grid = element_blank(),
    legend.position = "right",
    legend.title = element_text(size = 10, face = "bold"),
    legend.text = element_text(size = 9)
  )

print(p3)

# 训练最终模型
cat("\n训练LightGBM最终模型...\n")
lgb_params <- list(
  objective = "binary",
  metric = "binary_logloss",
  learning_rate = optimal_lgb_params$learning_rate,
  num_leaves = optimal_lgb_params$num_leaves,
  feature_fraction = optimal_lgb_params$feature_fraction,
  verbose = 0,
  seed = 123
)

lgb_final_model <- lgb.train(
  params = lgb_params,
  data = dtrain_lgb,
  nrounds = optimal_lgb_params$best_iter
)

# ==================== 3. 保存所有模型 ====================
desktop_path <- "C:/Users/田玲玲/Desktop/Model/"

# 保存LightGBM模型
saveRDS(lgb_final_model, paste0(desktop_path, "1-LightGBM_Night_final_model.rds"))
lgb_final_model$params
