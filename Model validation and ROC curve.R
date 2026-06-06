# 加载必要的包
library(randomForest)
library(xgboost)
library(lightgbm)
library(readxl)
library(pROC)
library(caret)
library(dplyr)

# ==================== 1. 数据导入与预处理 ====================
# 导入训练集和测试集
train <- read_excel(file.choose())
test <- read_excel(file.choose())

# 检查数据结构
cat("\n训练集维度：", dim(train), "\n")
cat("测试集维度：", dim(test), "\n")

# 提取第9列作为Y，第10-20列作为特征
extract_features_target <- function(data) {
  Y <- data[[9]]
  features <- data[, 10:17]
  return(list(Y = Y, features = features))
}

# 提取训练集和测试集
train_data <- extract_features_target(train)
test_data <- extract_features_target(test)

# ==================== 2. 数据检查和清理 ====================
# 检查Y的分布和值
cat("\n训练集Y分布：\n")
print(table(train_data$Y))
cat("\n测试集Y分布：\n")
print(table(test_data$Y))

# 确保Y是因子类型且只有两个水平
clean_labels <- function(Y) {
  # 移除NA值（如果存在）
  Y <- na.omit(Y)
  
  # 转换为因子
  Y <- as.factor(Y)
  
  # 检查是否有两个水平
  if (nlevels(Y) > 2) {
    cat("警告：Y有超过两个水平，取前两个水平\n")
    # 只保留前两个水平
    Y <- factor(Y, levels = levels(Y)[1:2])
  }
  
  # 确保水平为0和1
  levels(Y) <- c(0, 1)
  
  return(as.numeric(as.character(Y)))  # 返回数值型的0/1
}

# 清理标签
train_data$Y <- clean_labels(train_data$Y)
test_data$Y <- clean_labels(test_data$Y)

# 再次检查清理后的分布
cat("\n清理后训练集Y分布：\n")
print(table(train_data$Y))
cat("\n清理后测试集Y分布：\n")
print(table(test_data$Y))

# ==================== 3. 数据准备 ====================
# 随机森林数据
rf_train <- cbind(train_data$features, Y = as.factor(train_data$Y))
rf_test <- cbind(test_data$features, Y = as.factor(test_data$Y))

# XGBoost数据 - 确保标签是0/1
xgb_train_matrix <- as.matrix(train_data$features)
xgb_test_matrix <- as.matrix(test_data$features)

# 如果标签不是0/1，进行转换
if (!all(unique(train_data$Y) %in% c(0, 1))) {
  cat("转换标签为0/1...\n")
  # 假设原始标签是1/2或其他编码
  xgb_train_label <- ifelse(train_data$Y == min(train_data$Y), 0, 1)
  xgb_test_label <- ifelse(test_data$Y == min(test_data$Y), 0, 1)
} else {
  xgb_train_label <- train_data$Y
  xgb_test_label <- test_data$Y
}

# 检查标签是否为0/1
cat("\n检查XGBoost标签：\n")
cat("训练标签唯一值：", unique(xgb_train_label), "\n")
cat("测试标签唯一值：", unique(xgb_test_label), "\n")

# LightGBM数据 - 需要从0开始的整数
lgb_train_matrix <- as.matrix(train_data$features)
lgb_test_matrix <- as.matrix(test_data$features)
lgb_train_label <- train_data$Y
lgb_test_label <- test_data$Y

# ==================== 4. 模型训练 ====================
# 4.1 随机森林模型
cat("\n1. 训练随机森林模型...\n")
set.seed(123)
rf_model <- randomForest(
  Y ~ .,
  data = rf_train,
  mtry = 3,          # 每次分裂随机选择的特征数
  ntree = 282,       # 树的数量
  importance = TRUE # 计算变量重要性
)
cat("随机森林模型训练完成！\n")

# 4.2 XGBoost模型
cat("\n2. 训练XGBoost模型...\n")
# 创建DMatrix
dtrain <- xgb.DMatrix(data = xgb_train_matrix, label = xgb_train_label)
dtest <- xgb.DMatrix(data = xgb_test_matrix, label = xgb_test_label)

# 设置参数
xgb_params <- list(
  objective = "binary:logistic",
  eval_metric = "logloss",
  eta = 0.1,               # 学习率
  max_depth = 4,            # 树的最大深度
  colsample_bytree = 0.4,   # 特征采样比例
  verbosity = 1
)

# 训练模型
set.seed(123)
xgb_model <- xgb.train(
  params = xgb_params,
  data = dtrain,
  nrounds = 500,            # 最大迭代次数
  early_stopping_rounds = 50, # 早停轮数
  watchlist = list(train = dtrain, test = dtest),
  verbose = 1
)
cat("XGBoost模型训练完成！\n")
cat("最佳迭代次数：", xgb_model$best_iteration, "\n")

# 4.3 LightGBM模型
cat("\n3. 训练LightGBM模型...\n")
# 创建lgb.Dataset
lgb_train <- lgb.Dataset(data = lgb_train_matrix, label = lgb_train_label)
lgb_test <- lgb.Dataset(data = lgb_test_matrix, label = lgb_test_label, reference = lgb_train)

# 设置参数
lgb_params <- list(
  objective = "binary",
  metric = "binary_logloss",
  learning_rate = 0.05,     # 学习率
  num_leaves = 127,         # 叶子数量
  feature_fraction = 0.4,   # 特征采样比例
  verbose = -1
)

# 训练模型
set.seed(123)
lgb_model <- lgb.train(
  params = lgb_params,
  data = lgb_train,
  valids = list(test = lgb_test),
  nrounds = 500,
  early_stopping_rounds = 50,
  verbose = 1
)
cat("LightGBM模型训练完成！\n")
cat("最佳迭代次数：", lgb_model$best_iter, "\n")

# ==================== 5. 模型预测 ====================
# 5.1 随机森林预测
cat("\n1. 随机森林预测...\n")
rf_pred_prob <- predict(rf_model, test_data$features, type = "prob")[, 2]
rf_pred_class <- ifelse(rf_pred_prob > 0.5, 1, 0)

# 5.2 XGBoost预测
cat("2. XGBoost预测...\n")
xgb_pred_prob <- predict(xgb_model, dtest)
xgb_pred_class <- ifelse(xgb_pred_prob > 0.5, 1, 0)

# 5.3 LightGBM预测
cat("3. LightGBM预测...\n")
lgb_pred_prob <- predict(lgb_model, lgb_test_matrix)
lgb_pred_class <- ifelse(lgb_pred_prob > 0.5, 1, 0)

# 5.4 集成模型（软投票）计算三个模型预测概率的平均值
ensemble_pred_prob <- (rf_pred_prob + xgb_pred_prob + lgb_pred_prob) / 3
ensemble_pred_class <- ifelse(ensemble_pred_prob > 0.5, 1, 0)

# 真实标签
true_labels <- test_data$Y

# ==================== 6. 模型评估 ====================
# 定义评估函数
evaluate_model <- function(pred_prob, pred_class, true_labels, model_name) {
  # 确保所有向量长度相同
  if (length(pred_class) != length(true_labels) || length(pred_prob) != length(true_labels)) {
    stop(paste(model_name, ": 预测结果和真实标签长度不一致"))
  }
  
  # 计算混淆矩阵
  cm <- confusionMatrix(factor(pred_class, levels = c(0, 1)), 
                        factor(true_labels, levels = c(0, 1)))
  
  # 计算AUC
  roc_obj <- roc(true_labels, pred_prob, quiet = TRUE)
  auc_val <- auc(roc_obj)
  
  # 返回结果
  results <- list(
    model = model_name,
    accuracy = cm$overall["Accuracy"],
    sensitivity = cm$byClass["Sensitivity"],
    specificity = cm$byClass["Specificity"],
    precision = cm$byClass["Precision"],
    recall = cm$byClass["Recall"],
    f1 = 2 * (cm$byClass["Precision"] * cm$byClass["Recall"]) / 
      (cm$byClass["Precision"] + cm$byClass["Recall"]),
    auc = auc_val
  )
  
  return(results)
}

# 评估所有模型
rf_results <- evaluate_model(rf_pred_prob, rf_pred_class, true_labels, "随机森林")
xgb_results <- evaluate_model(xgb_pred_prob, xgb_pred_class, true_labels, "XGBoost")
lgb_results <- evaluate_model(lgb_pred_prob, lgb_pred_class, true_labels, "LightGBM")
ensemble_results <- evaluate_model(ensemble_pred_prob, ensemble_pred_class, true_labels, "集成模型")

# 合并结果
all_results <- rbind(
  data.frame(rf_results),
  data.frame(xgb_results),
  data.frame(lgb_results),
  data.frame(ensemble_results)
)

# 显示结果
cat("\n模型性能对比：\n")
print(all_results)

# ==================== 7. 可视化结果 ====================
# 7.1 绘制ROC曲线
library(ggplot2)

# 创建ROC数据
roc_data <- data.frame()
model_names <- c("随机森林", "XGBoost", "LightGBM", "集成模型")
model_colors <- c("随机森林" = "#1f77b4", 
                  "XGBoost" = "#ff7f0e", 
                  "LightGBM" = "#2ca02c", 
                  "集成模型" = "#d62728")

for (model_name in model_names) {
  if (model_name == "随机森林") {
    pred_prob <- rf_pred_prob
  } else if (model_name == "XGBoost") {
    pred_prob <- xgb_pred_prob
  } else if (model_name == "LightGBM") {
    pred_prob <- lgb_pred_prob
  } else {
    pred_prob <- ensemble_pred_prob
  }
  
  roc_obj <- roc(true_labels, pred_prob, quiet = TRUE)
  temp_data <- data.frame(
    FPR = 1 - roc_obj$specificities,
    TPR = roc_obj$sensitivities,
    Model = model_name,
    AUC = round(auc(roc_obj), 3)
  )
  roc_data <- rbind(roc_data, temp_data)
}

# 计算每个模型的AUC值用于图例标签
model_aucs <- roc_data %>%
  group_by(Model) %>%
  summarize(AUC = first(AUC)) %>%
  mutate(label = paste0(Model, " (AUC = ", AUC, ")"))

# 更新ROC数据中的Model列为包含AUC的标签
roc_data <- roc_data %>%
  left_join(model_aucs, by = c("Model", "AUC")) %>%
  mutate(Model_label = label)

# 绘制ROC曲线
p_roc <- ggplot(roc_data, aes(x = FPR, y = TPR, color = Model_label)) +
  geom_line(size = 1.2) +  # 所有模型都使用实线
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50", size = 0.8) +
  labs(
    title = "Night_ROC曲线对比",
    x = "假阳性率 (1 - 特异度)",
    y = "真阳性率 (敏感度)",
    color = NULL  # 移除图例标题
  ) +
  theme_classic() +  # 使用经典主题，有边框且刻度线在内侧
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 16),
    panel.border = element_rect(color = "black", fill = NA, size = 0.8),  # 添加边框
    legend.position = c(0.95, 0.05),  # 图例放在右下角
    legend.justification = c(1, 0),  # 图例对齐到右下角
    legend.text = element_text(size = 11),
    legend.background = element_blank(),  # 移除图例背景
    legend.key = element_blank(),  # 移除图例键背景
    legend.box.background = element_blank(),  # 移除图例外框背景
    legend.box = element_blank(),  # 移除图例外框
    axis.title = element_text(size = 13),
    axis.text = element_text(size = 11),
    axis.line = element_line(color = "black", size = 0.6),  # 坐标轴线
    axis.ticks = element_line(color = "black", size = 0.6),  # 刻度线
    axis.ticks.length = unit(0.15, "cm")  # 刻度线长度
  ) +
  scale_color_manual(
    values = setNames(model_colors[model_names], 
                      model_aucs$label[match(model_names, model_aucs$Model)])
  ) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), expand = c(0, 0.01)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), expand = c(0, 0.01)) +
  coord_fixed()  # 保持坐标轴比例一致

print(p_roc)

# ==================== 9. 保存结果 ====================
desktop_path <- "C:/Users/田玲玲/Desktop/Model/"
# 9.1 保存模型
saveRDS(rf_model, paste0(desktop_path, "2-Night_RF_model.rds"))
saveRDS(xgb_model, paste0(desktop_path, "2-Night_XGBoost_model.rds"))
saveRDS(lgb_model, paste0(desktop_path, "2-Night_LightGBM_model.rds"))
