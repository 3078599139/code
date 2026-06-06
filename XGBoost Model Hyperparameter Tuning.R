# 加载包
library(xgboost)
library(ggplot2)
library(readxl)
library(reshape2)
library(dplyr)
library(viridis)

# 导入数据
data <- read_excel(file.choose())

# 提取第9列作为Y，第10-30列作为特征
Y <- data[[9]]
features_data <- data[, 10:30]

# 检查数据：确认分类变量已经是0/1编码
cat("数据维度：\n")
cat("Y变量长度：", length(Y), "\n")
cat("特征矩阵维度：", dim(features_data), "\n\n")
cat("Y变量分布：\n")
print(table(Y))

# 检查是否有缺失值
if (any(is.na(features_data))) {
  cat("\n警告：特征矩阵中存在缺失值！\n")
  # 使用列均值填充缺失值
  for (col in 1:ncol(features_data)) {
    if (any(is.na(features_data[, col]))) {
      features_data[is.na(features_data[, col]), col] <- 
        mean(features_data[, col], na.rm = TRUE)
    }
  }
}

if (any(is.na(Y))) {
  cat("警告：标签中存在缺失值！\n")
  Y[is.na(Y)] <- median(Y, na.rm = TRUE)
}

# 转换为矩阵（XGBoost要求）
features_matrix <- as.matrix(features_data)
label <- as.numeric(Y) - 1  # XGBoost要求二分类标签从0开始

# 检查标签是否已经是0/1
if (!all(unique(label) %in% c(0, 1))) {
  cat("警告：标签不是标准的0/1编码，已自动转换\n")
  label <- as.numeric(as.factor(label)) - 1
}

cat("\n标签分布（转换后）：\n")
print(table(label))

# 获取特征数量
num_features <- ncol(features_matrix)
cat("\n特征数量：", num_features, "\n")

# 创建DMatrix对象
dtrain <- xgb.DMatrix(data = features_matrix, label = label)

# 只选择3个核心参数进行调参，其他参数使用默认值
params_grid <- expand.grid(
  # 学习率：控制每棵树的贡献 (X轴)
  eta = c(0.01, 0.1, 0.15, 0.2),
  
  # 树的最大深度：控制树的复杂度 (Y轴)
  max_depth = c(4, 5, 6, 7),
  
  # 列采样率：类似随机森林的mtry (颜色深度)
  colsample_bytree = c(0.4, 0.6, 0.8, 1.0)
)

cat("参数网格大小：", nrow(params_grid), "个组合\n")

results <- data.frame()

# 进度条设置
pb <- txtProgressBar(min = 0, max = nrow(params_grid), style = 3)

# Hyperparameter tuning loop
for(i in 1:nrow(params_grid)){
  setTxtProgressBar(pb, i)
  
  # 只使用3个参数，其他使用默认值
  current_params <- list(
    objective = "binary:logistic",
    eval_metric = "logloss",
    eta = params_grid$eta[i],
    max_depth = params_grid$max_depth[i],
    colsample_bytree = params_grid$colsample_bytree[i]
  )
  
  set.seed(123)
  
  # 尝试运行交叉验证
  cv_result <- tryCatch({
    cv_model <- xgb.cv(
      params = current_params,
      data = dtrain,
      nrounds = 100,
      nfold = 5,
      early_stopping_rounds = 20,
      verbose = 0,
      stratified = TRUE
    )
    
    # 检查是否有有效的best_iteration
    if (is.null(cv_model$best_iteration) || cv_model$best_iteration == 0) {
      # 如果没有找到有效的迭代，尝试用最后一个迭代的结果
      best_iter <- ifelse(nrow(cv_model$evaluation_log) > 0, 
                          nrow(cv_model$evaluation_log), 
                          1)
      best_logloss <- ifelse(best_iter > 0, 
                             cv_model$evaluation_log$test_logloss_mean[best_iter], 
                             NA)
    } else {
      best_iter <- cv_model$best_iteration
      best_logloss <- cv_model$evaluation_log$test_logloss_mean[best_iter]
    }
    
    # 获取AUC
    if (!is.na(best_logloss) && best_iter > 0 && 
        "test_auc_mean" %in% colnames(cv_model$evaluation_log)) {
      best_auc <- cv_model$evaluation_log$test_auc_mean[best_iter]
    } else {
      best_auc <- NA
    }
    
    # 返回结果
    data.frame(
      eta = params_grid$eta[i],
      max_depth = params_grid$max_depth[i],
      colsample_bytree = params_grid$colsample_bytree[i],
      logloss = best_logloss,
      auc = best_auc,
      nrounds = best_iter,
      status = "success"
    )
  })
  
  results <- rbind(results, cv_result)
}
close(pb)

# 按logloss排序
results <- results[order(results$logloss), ]

# 输出最佳参数组合
optimal_params <- results[which.min(results$logloss), ]
cat("\n\n最优参数组合：\n")
cat("eta =", optimal_params$eta, "\n")
cat("max_depth =", optimal_params$max_depth, "\n")
cat("colsample_bytree =", optimal_params$colsample_bytree, "\n")
cat("最佳logloss =", round(optimal_params$logloss, 4), "\n")

# 创建一个数据透视表：以eta为行，max_depth为列，每个单元格显示colsample_bytree=0.8时的logloss
library(tidyr)

# 创建基础热图数据
heatmap_data <- results %>%
  group_by(eta, max_depth, colsample_bytree) %>%
  summarise(mean_logloss = mean(logloss), .groups = 'drop')

# 方法1：三维热图（eta为X轴，max_depth为Y轴，colsample_bytree为颜色）
p1 <- ggplot(heatmap_data, aes(x = factor(eta), y = factor(max_depth))) +
  geom_tile(aes(fill = mean_logloss), color = "white", size = 0.5) +
  geom_text(aes(label = round(mean_logloss, 3), color = mean_logloss), 
            size = 3, fontface = "bold") +
  scale_fill_viridis(name = "LogLoss", option = "plasma", direction = -1) +
  scale_color_gradient(low = "white", high = "black", guide = "none") +
  labs(
    title = "All_XGBoost三维参数调优热图",
    x = "Learning Rate (eta)", 
    y = "Max Depth"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    plot.subtitle = element_text(hjust = 0.5, size = 10),
    axis.text.x = element_text(angle = 0, vjust = 0.5),
    legend.position = "right",
    panel.grid = element_blank()
  ) +
  facet_wrap(~ colsample_bytree, nrow = 1, 
             labeller = labeller(colsample_bytree = function(x) paste0("colsample_bytree = ", x)))

print(p1)

# 使用最优参数训练最终模型
final_params <- list(
  objective = "binary:logistic",
  eval_metric = "logloss",
  eta = optimal_params$eta,
  max_depth = optimal_params$max_depth,
  colsample_bytree = optimal_params$colsample_bytree
)

set.seed(123)
final_model <- xgb.train(
  params = final_params,
  data = dtrain,
  nrounds = optimal_params$nrounds,
  verbose = 1
)

# 保存模型到桌面
desktop_path <- "C:/Users/田玲玲/Desktop/Model/"
saveRDS(final_model, paste0(desktop_path, "1-XGBoost_Night_final_model.rds"))
cat("\n模型已保存为：", model_path, "\n")
