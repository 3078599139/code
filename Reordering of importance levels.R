# 加载必要的包
# install.packages("vip")
library(randomForest)
library(xgboost)
library(lightgbm)
library(vip)
library(ggplot2)
library(readxl)
library(dplyr)
library(pROC)

# ==================== 1. 数据导入与预处理 ====================
# 导入训练集
train <- read_excel(file.choose())

# 创建与模型训练时完全一致的数据预处理函数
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

# 应用数据预处理
train_data <- extract_features_target(train)

# 显示数据结构
cat("数据结构：\n")
cat("样本数：", nrow(train_data), "\n")
cat("变量数：", ncol(train_data), "\n")
cat("Y变量分布：\n")
print(table(train_data$Y))
cat("第1个特征（分类变量）分布：\n")
print(table(train_data[[2]]))
cat("第2个特征（分类变量）分布：\n")
print(table(train_data[[3]]))

# ==================== 2. 加载已训练好的模型 ====================
# 设置模型路径
model_path <- "C:/Users/田玲玲/Desktop/Model/"

# 加载随机森林模型
cat("加载随机森林模型...\n")
rf_model <- readRDS(paste0(model_path, "1-RF_Day_final_model.rds"))
cat("随机森林模型加载完成！\n\n")

# 加载XGBoost模型
cat("加载XGBoost模型...\n")
xgb_model <- readRDS(paste0(model_path, "1-XGBoost_Day_final_model.rds"))
cat("XGBoost模型加载完成！\n\n")

# 加载LightGBM模型
cat("加载LightGBM模型...\n")
lgb_model <- readRDS(paste0(model_path, "1-LightGBM_Day_final_model.rds"))
cat("LightGBM模型加载完成！\n\n")

# ==================== 3. 准备各模型专用数据集 ====================
# 随机森林数据（保持原始因子格式）
cat("准备随机森林数据...\n")
rf_data <- train_data

# XGBoost数据（转换为数值矩阵）
cat("准备XGBoost数据...\n")
xgb_data <- train_data[, -1]  # 移除Y列

# 将因子变量转换为数值（保持与训练时一致）
xgb_data[[1]] <- as.numeric(as.character(xgb_data[[1]]))  # 第一个因子特征
xgb_data[[2]] <- as.numeric(as.character(xgb_data[[2]]))  # 第二个因子特征

# 转换为矩阵
xgb_features <- as.matrix(xgb_data)

# 创建Y的数值标签（0/1编码）
xgb_y <- as.numeric(as.factor(train_data$Y)) - 1
if (min(xgb_y) != 0 || max(xgb_y) != 1) {
  unique_vals <- unique(xgb_y)
  if (length(unique_vals) == 2) {
    xgb_y <- ifelse(xgb_y == min(unique_vals), 0, 1)
  }
}

cat("XGBoost标签分布：\n")
print(table(xgb_y))

# LightGBM数据（与XGBoost相同格式）
cat("准备LightGBM数据...\n")
lgb_features <- xgb_features
lgb_y <- xgb_y

# ==================== 4. 随机森林置换重要性分析（含P值） ====================
# 计算置换重要性函数（带P值计算）
calculate_permutation_importance_rf_with_pvalue <- function(model, data, target_var, n_perm = 100) {
  
  # 提取特征和目标变量
  features <- data[, !colnames(data) %in% target_var]
  target <- data[[target_var]]
  
  # 获取基准预测
  cat("计算基准AUC...\n")
  baseline_pred <- predict(model, data, type = "prob")[, 2]
  baseline_auc <- pROC::auc(pROC::roc(target, baseline_pred, quiet = TRUE))
  cat(sprintf("基准AUC: %.4f\n", baseline_auc))
  
  # 对每个特征计算重要性
  results <- data.frame()
  
  for (feature_name in colnames(features)) {
    cat(sprintf("处理特征: %s\n", feature_name))
    
    auc_changes <- numeric(n_perm)
    
    for (i in 1:n_perm) {
      # 复制数据
      temp_data <- data
      
      # 随机打乱该特征的值（保持数据类型不变）
      original_type <- class(temp_data[[feature_name]])
      shuffled_values <- sample(temp_data[[feature_name]])
      
      # 保持原始数据类型
      if (original_type == "factor") {
        temp_data[[feature_name]] <- factor(shuffled_values, 
                                            levels = levels(temp_data[[feature_name]]))
      } else {
        temp_data[[feature_name]] <- shuffled_values
      }
      
      # 计算打乱后的AUC
      perm_pred <- predict(model, temp_data, type = "prob")[, 2]
      perm_auc <- pROC::auc(pROC::roc(target, perm_pred, quiet = TRUE))
      
      # 计算AUC下降
      auc_changes[i] <- baseline_auc - perm_auc
    }
    
    # 计算平均重要性
    avg_importance <- mean(auc_changes)
    std_importance <- sd(auc_changes)
    
    # 计算P值（单侧检验：重要性 > 0）
    p_value <- sum(auc_changes <= 0) / n_perm
    
    # 添加显著性标注
    significance <- ifelse(p_value < 0.001, "***",
                           ifelse(p_value < 0.01, "**",
                                  ifelse(p_value < 0.05, "*", "")))
    
    results <- rbind(results, data.frame(
      Feature = feature_name,
      Importance = avg_importance,
      StdDev = std_importance,
      Lower95 = avg_importance - 1.96 * std_importance / sqrt(n_perm),
      Upper95 = avg_importance + 1.96 * std_importance / sqrt(n_perm),
      P_value = p_value,
      Significance = significance,
      stringsAsFactors = FALSE
    ))
  }
  
  # 按重要性降序排序
  results <- results[order(-results$Importance), ]
  
  return(results)
}

# 计算随机森林置换重要性（带P值）
cat("\n开始计算随机森林置换重要性（带P值）...\n")
set.seed(123)

tryCatch({
  RF_perm_importance <- calculate_permutation_importance_rf_with_pvalue(
    model = rf_model,
    data = rf_data,
    target_var = "Y",
    n_perm = 100
  )
  cat("\n随机森林置换重要性计算完成！\n")
  
  # 显示显著性结果
  cat("\n随机森林特征重要性显著性统计：\n")
  print(table(RF_perm_importance$Significance))
  
  # 可视化随机森林置换重要性（带显著性标记）
  top_features_rf <- RF_perm_importance[1:min(21, nrow(RF_perm_importance)), ]
  
  # 创建带显著性标记的特征名称
  top_features_rf$Feature_with_sig <- paste0(
    top_features_rf$Feature, 
    ifelse(top_features_rf$Significance != "", 
           paste0(" ", top_features_rf$Significance), 
           "")
  )
  
  p1 <- ggplot(top_features_rf, aes(x = reorder(Feature_with_sig, Importance), y = Importance)) +
    geom_bar(stat = "identity", fill = "steelblue", alpha = 0.8) +
    geom_errorbar(aes(ymin = Lower95, ymax = Upper95), 
                  width = 0.2, color = "darkorange", alpha = 0.7) +
    coord_flip() +
    labs(
      title = "Day_随机森林置换重要性（带P值）",
      subtitle = paste("基于AUC下降幅度，误差条表示95%置信区间\n",
                       "显著性标注：*** p<0.001, ** p<0.01, * p<0.05"),
      x = "特征（带显著性标注）",
      y = "重要性（AUC下降）"
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
      plot.subtitle = element_text(hjust = 0.5, size = 10),
      axis.text.y = element_text(size = 10),
      axis.title = element_text(size = 12),
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(color = "black", fill = NA, linewidth = 0.8),
      panel.background = element_rect(fill = "white"),
      axis.line.x = element_line(color = "black", linewidth = 0.8),
      axis.ticks.x = element_line(color = "black", linewidth = 0.5),
      axis.ticks.length.x = unit(-0.15, "cm"),
      axis.line.y = element_blank(),
      axis.ticks.y = element_line(color = "black", linewidth = 0.5)
    )
  
  print(p1)
  
})

# ==================== 5. XGBoost置换重要性分析（含P值） ====================
# XGBoost置换重要性计算函数（带P值）
calculate_permutation_importance_xgb_with_pvalue <- function(model, features_matrix, target_vector, feature_names, n_perm = 100) {
  
  cat("计算基准AUC...\n")
  baseline_pred <- predict(model, features_matrix)
  baseline_auc <- pROC::auc(pROC::roc(target_vector, baseline_pred, quiet = TRUE))
  cat(sprintf("基准AUC: %.4f\n", baseline_auc))
  
  results <- data.frame()
  
  for (feature_idx in 1:ncol(features_matrix)) {
    feature_name <- feature_names[feature_idx]
    cat(sprintf("处理特征: %s\n", feature_name))
    
    auc_changes <- numeric(n_perm)
    
    for (i in 1:n_perm) {
      # 复制特征矩阵
      temp_features <- features_matrix
      
      # 随机打乱该特征的值
      temp_features[, feature_idx] <- sample(temp_features[, feature_idx])
      
      # 计算打乱后的预测
      perm_pred <- predict(model, temp_features)
      perm_auc <- pROC::auc(pROC::roc(target_vector, perm_pred, quiet = TRUE))
      
      # 计算AUC下降
      auc_changes[i] <- baseline_auc - perm_auc
    }
    
    # 计算统计量
    avg_importance <- mean(auc_changes)
    std_importance <- sd(auc_changes)
    
    # 计算P值（单侧检验：重要性 > 0）
    p_value <- sum(auc_changes <= 0) / n_perm
    
    # 添加显著性标注
    significance <- ifelse(p_value < 0.001, "***",
                           ifelse(p_value < 0.01, "**",
                                  ifelse(p_value < 0.05, "*", "")))
    
    results <- rbind(results, data.frame(
      Feature = feature_name,
      Importance = avg_importance,
      StdDev = std_importance,
      Lower95 = avg_importance - 1.96 * std_importance / sqrt(n_perm),
      Upper95 = avg_importance + 1.96 * std_importance / sqrt(n_perm),
      P_value = p_value,
      Significance = significance,
      stringsAsFactors = FALSE
    ))
  }
  
  # 按重要性降序排序
  results <- results[order(-results$Importance), ]
  
  return(results)
}

# 计算XGBoost置换重要性（带P值）
set.seed(123)
tryCatch({
  xgb_perm_importance <- calculate_permutation_importance_xgb_with_pvalue(
    model = xgb_model,
    features_matrix = xgb_features,
    target_vector = xgb_y,
    feature_names = colnames(xgb_data),
    n_perm = 100
  )
  
  cat("\nXGBoost置换重要性计算完成！\n")
  
  # 显示显著性结果
  cat("\nXGBoost特征重要性显著性统计：\n")
  print(table(xgb_perm_importance$Significance))
  
  # 可视化XGBoost置换重要性
  top_features_xgb <- xgb_perm_importance[1:min(21, nrow(xgb_perm_importance)), ]
  
  # 创建带显著性标记的特征名称
  top_features_xgb$Feature_with_sig <- paste0(
    top_features_xgb$Feature, 
    ifelse(top_features_xgb$Significance != "", 
           paste0(" ", top_features_xgb$Significance), 
           "")
  )
  
  p2 <- ggplot(top_features_xgb, aes(x = reorder(Feature_with_sig, Importance), y = Importance)) +
    geom_bar(stat = "identity", fill = "steelblue", alpha = 0.8) +
    geom_errorbar(aes(ymin = Lower95, ymax = Upper95), 
                  width = 0.2, color = "darkorange", alpha = 0.7) +
    coord_flip() +
    labs(
      title = "Day_XGBoost置换重要性（带P值）",
      subtitle = paste("基于AUC下降幅度，误差条表示95%置信区间\n",
                       "显著性标注：*** p<0.001, ** p<0.01, * p<0.05"),
      x = "特征（带显著性标注）",
      y = "重要性（AUC下降）"
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
      plot.subtitle = element_text(hjust = 0.5, size = 10),
      axis.text.y = element_text(size = 10),
      axis.title = element_text(size = 12),
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(color = "black", fill = NA, linewidth = 0.8),
      panel.background = element_rect(fill = "white"),
      axis.line.x = element_line(color = "black", linewidth = 0.8),
      axis.ticks.x = element_line(color = "black", linewidth = 0.5),
      axis.ticks.length.x = unit(-0.15, "cm"),
      axis.line.y = element_blank(),
      axis.ticks.y = element_line(color = "black", linewidth = 0.5)
    )
  
  print(p2)
  
}, error = function(e) {
  cat("\nXGBoost置换重要性计算失败：\n")
  cat("错误信息：", e$message, "\n")
})

# ==================== 6. LightGBM置换重要性分析（含P值） ====================
# LightGBM置换重要性计算函数（带P值）
calculate_permutation_importance_lgb_with_pvalue <- function(model, features_matrix, target_vector, feature_names, n_perm = 100) {
  
  cat("计算基准AUC...\n")
  baseline_pred <- predict(model, features_matrix)
  baseline_auc <- pROC::auc(pROC::roc(target_vector, baseline_pred, quiet = TRUE))
  cat(sprintf("基准AUC: %.4f\n", baseline_auc))
  
  results <- data.frame()
  
  for (feature_idx in 1:ncol(features_matrix)) {
    feature_name <- feature_names[feature_idx]
    cat(sprintf("处理特征: %s\n", feature_name))
    
    auc_changes <- numeric(n_perm)
    
    for (i in 1:n_perm) {
      # 复制特征矩阵
      temp_features <- features_matrix
      
      # 随机打乱该特征的值
      temp_features[, feature_idx] <- sample(temp_features[, feature_idx])
      
      # 计算打乱后的预测
      perm_pred <- predict(model, temp_features)
      perm_auc <- pROC::auc(pROC::roc(target_vector, perm_pred, quiet = TRUE))
      
      # 计算AUC下降
      auc_changes[i] <- baseline_auc - perm_auc
    }
    
    # 计算统计量
    avg_importance <- mean(auc_changes)
    std_importance <- sd(auc_changes)
    
    # 计算P值（单侧检验：重要性 > 0）
    p_value <- sum(auc_changes <= 0) / n_perm
    
    # 添加显著性标注
    significance <- ifelse(p_value < 0.001, "***",
                           ifelse(p_value < 0.01, "**",
                                  ifelse(p_value < 0.05, "*", "")))
    
    results <- rbind(results, data.frame(
      Feature = feature_name,
      Importance = avg_importance,
      StdDev = std_importance,
      Lower95 = avg_importance - 1.96 * std_importance / sqrt(n_perm),
      Upper95 = avg_importance + 1.96 * std_importance / sqrt(n_perm),
      P_value = p_value,
      Significance = significance,
      stringsAsFactors = FALSE
    ))
  }
  
  # 按重要性降序排序
  results <- results[order(-results$Importance), ]
  
  return(results)
}

# 计算LightGBM置换重要性（带P值）
set.seed(123)
tryCatch({
  lgb_perm_importance <- calculate_permutation_importance_lgb_with_pvalue(
    model = lgb_model,
    features_matrix = lgb_features,
    target_vector = lgb_y,
    feature_names = colnames(xgb_data),
    n_perm = 100
  )
  
  cat("\nLightGBM置换重要性计算完成！\n")
  
  # 显示显著性结果
  cat("\nLightGBM特征重要性显著性统计：\n")
  print(table(lgb_perm_importance$Significance))
  
  # 可视化LightGBM置换重要性
  top_features_lgb <- lgb_perm_importance[1:min(21, nrow(lgb_perm_importance)), ]
  
  # 创建带显著性标记的特征名称
  top_features_lgb$Feature_with_sig <- paste0(
    top_features_lgb$Feature, 
    ifelse(top_features_lgb$Significance != "", 
           paste0(" ", top_features_lgb$Significance), 
           "")
  )
  
  p3 <- ggplot(top_features_lgb, aes(x = reorder(Feature_with_sig, Importance), y = Importance)) +
    geom_bar(stat = "identity", fill = "steelblue", alpha = 0.8) +
    geom_errorbar(aes(ymin = Lower95, ymax = Upper95), 
                  width = 0.2, color = "darkorange", alpha = 0.7) +
    coord_flip() +
    labs(
      title = "Day_LightGBM置换重要性（带P值）",
      subtitle = paste("基于AUC下降幅度，误差条表示95%置信区间\n",
                       "显著性标注：*** p<0.001, ** p<0.01, * p<0.05"),
      x = "特征（带显著性标注）",
      y = "重要性（AUC下降）"
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
      plot.subtitle = element_text(hjust = 0.5, size = 10),
      axis.text.y = element_text(size = 10),
      axis.title = element_text(size = 12),
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(color = "black", fill = NA, linewidth = 0.8),
      panel.background = element_rect(fill = "white"),
      axis.line.x = element_line(color = "black", linewidth = 0.8),
      axis.ticks.x = element_line(color = "black", linewidth = 0.5),
      axis.ticks.length.x = unit(-0.15, "cm"),
      axis.line.y = element_blank(),
      axis.ticks.y = element_line(color = "black", linewidth = 0.5)
    )
  
  print(p3)
  
}, error = function(e) {
  cat("\nLightGBM置换重要性计算失败：\n")
  cat("错误信息：", e$message, "\n")
})

# ==================== 7. 综合结果分析 ====================
# 提取显著特征（p < 0.05）
rf_sig_features <- RF_perm_importance$Feature[RF_perm_importance$P_value < 0.05]
xgb_sig_features <- xgb_perm_importance$Feature[xgb_perm_importance$P_value < 0.05]
lgb_sig_features <- lgb_perm_importance$Feature[lgb_perm_importance$P_value < 0.05]

cat("\n" + rep("=", 60) + "\n")
cat("综合结果分析\n")
cat(rep("=", 60) + "\n")

cat(sprintf("随机森林显著特征数量（p<0.05）: %d\n", length(rf_sig_features)))
cat(sprintf("XGBoost显著特征数量（p<0.05）: %d\n", length(xgb_sig_features)))
cat(sprintf("LightGBM显著特征数量（p<0.05）: %d\n", length(lgb_sig_features)))

# 找出在所有模型中均显著的特征
common_sig_features <- Reduce(intersect, list(rf_sig_features, xgb_sig_features, lgb_sig_features))
cat(sprintf("\n在所有模型中均显著的特征（p<0.05）: %d个\n", length(common_sig_features)))
if (length(common_sig_features) > 0) {
  cat("这些特征是：", paste(common_sig_features, collapse = ", "), "\n")
}

# 找出在任意两个模型中显著的特征
pairwise_sig_features <- list()
model_names <- c("随机森林", "XGBoost", "LightGBM")
feature_lists <- list(rf_sig_features, xgb_sig_features, lgb_sig_features)

for (i in 1:2) {
  for (j in (i+1):3) {
    common <- intersect(feature_lists[[i]], feature_lists[[j]])
    if (length(common) > 0) {
      cat(sprintf("\n在%s和%s中均显著的特征: %d个\n", 
                  model_names[i], model_names[j], length(common)))
      cat(paste(common, collapse = ", "), "\n")
    }
  }
}
