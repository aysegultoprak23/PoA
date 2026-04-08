clc;
clear;

%% 1) Veri okuma
data = readtable('bifacialdataset.xlsx');   % dosya adını düzenle

% %% 2) Sıfırları silinecek sütunlar
% cols = {'GHI',...
%     };
% 
% for i = 1:length(cols)
%     colName = cols{i};
%     zero_rows = data.(colName) == 0;
%     data(zero_rows, :) = [];
% end
%% 2) Giriş (X) değişkenleri
X = data{:, {'GHI', 'DHI', 'DNI', ...
    'Testbed_Albedo', 'Temperature_C', 'WindSpeed_mps', ...
    'Reflector','ArrayAzimuth_deg'...
    'hour_sin', 'hour_cos','month_sin','month_cos'}};

% 'ArrayAzimuth_deg'

%% 3) Çıkış (Y) değişkenleri
Y = data{:, {'Front_PoA', 'Rear_PoA'}};   % [N x 2]


%% 4) Girişleri normalize et

rng(1,'twister');   % veya rng(0);  Rastgeleliği sabitle
X_raw = X;
[X, muX, sigmaX] = zscore(X);


% [X, ~, ~] = zscore(X);


% Bazı sabitler
[N, ~]      = size(X);
K           = 5;                 % 5-fold CV
numModels   = 6;
targetNames = {'Front\_PoA','Rear\_PoA'};

% Sonuçları saklamak için
RMSE_ort_all = zeros(2, numModels);
MAE_ort_all  = zeros(2, numModels);
r_ort_all    = zeros(2, numModels);

Ypred_all = cell(2, numModels);  % her hedef için, her model için [N x 1] tahmin
RF_model  = cell(2,1);           % her hedef için son RF modeli

%% 5) FRONT ve REAR için döngü
for t = 1:2
    fprintf('\n==== Target: %s ====\n', targetNames{t});

    % Hedef vektör (gerçek ölçek)
    Y_target = Y(:, t);

    % Hedefi normalize et
    [Y_norm, muY(t), sigmaY(t)] = zscore(Y_target);

    % 5-fold CV tanımı
    cv = cvpartition(N,'KFold',K);

    % Fold bazlı metrikler
    MSE1 = zeros(K,1); MSE2 = zeros(K,1); MSE3 = zeros(K,1);
    MSE4 = zeros(K,1); MSE5 = zeros(K,1); MSE6 = zeros(K,1);

    MAE1 = zeros(K,1); MAE2 = zeros(K,1); MAE3 = zeros(K,1);
    MAE4 = zeros(K,1); MAE5 = zeros(K,1); MAE6 = zeros(K,1);

    r1 = zeros(K,1); r2 = zeros(K,1); r3 = zeros(K,1);
    r4 = zeros(K,1); r5 = zeros(K,1); r6 = zeros(K,1);

    % Her model için global tahmin vektörü (normalize edilmiş)
    Yp1 = zeros(N,1);
    Yp2 = zeros(N,1);
    Yp3 = zeros(N,1);
    Yp4 = zeros(N,1);
    Yp5 = zeros(N,1);
    Yp6 = zeros(N,1);

    %% KATLAMALI EĞİTİM & TEST
    for k = 1:K
        fprintf('--- Fold %d/%d ---\n', k, K);

        idxTrain = training(cv, k);
        idxTest  = test(cv, k);

        Xtrain = X(idxTrain,:);
        Xtest  = X(idxTest,:);

        Ytrain = Y_norm(idxTrain);
        Ytest  = Y_norm(idxTest);

        % === REGRESYON MODELLERİ ===
        % 1) Linear Regression
        reg1 = fitlm(Xtrain, Ytrain);

        % 2) KNN Regression
        reg2 = KDTreeSearcher(Xtrain);                      % eğitim verisinden ağaç
        [idxNN, dist] = knnsearch(reg2, Xtest, 'K', 3);     % her test örneği için 3 komşu

        % 3) SVR
        reg3 = fitrsvm(Xtrain, Ytrain, ...
            'KernelFunction','gaussian', ...
            'KernelScale','auto', ...
            'Standardize',true);

        % 4) Random Forest (Bagging)
        reg4 = fitrensemble(Xtrain, Ytrain, ...
            'Method','Bag', ...
            'NumLearningCycles',100, ...
            'Learners','tree');

        % 5) Gradient Boosting (XGBoost benzeri)
        reg5 = fitrensemble(Xtrain, Ytrain, ...
            'Method','LSBoost', ...
            'NumLearningCycles',200, ...
            'LearnRate',0.1);

        % 6) MLP (Multi-Layer Perceptron)
        reg6 = fitnet([10 5],'trainlm');   % 2 gizli katman: 10-5 nöron
        reg6.trainParam.showWindow = false;
        reg6.trainParam.epochs = 300;
        reg6 = train(reg6, Xtrain', Ytrain');

        % === Tahmin (normalize ölçekte) ===
        Ypred1 = predict(reg1, Xtest);

        w = 1 ./ (dist + eps);                      % mesafe ağırlıkları
        Ypred2 = sum(w .* Ytrain(idxNN), 2) ./ sum(w, 2);   % KNN tahmini

        Ypred3 = predict(reg3, Xtest);
        Ypred4 = predict(reg4, Xtest);
        Ypred5 = predict(reg5, Xtest);
        Ypred6 = reg6(Xtest')';

        % Global vektörlere yerleştir
        Yp1(idxTest) = Ypred1;
        Yp2(idxTest) = Ypred2;
        Yp3(idxTest) = Ypred3;
        Yp4(idxTest) = Ypred4;
        Yp5(idxTest) = Ypred5;
        Yp6(idxTest) = Ypred6;

        % === Hata Hesabı (normalize ölçekte) ===
        errors1 = Ytest - Ypred1;
        errors2 = Ytest - Ypred2;
        errors3 = Ytest - Ypred3;
        errors4 = Ytest - Ypred4;
        errors5 = Ytest - Ypred5;
        errors6 = Ytest - Ypred6;

        MSE1(k)  = mean(errors1.^2);
        MSE2(k)  = mean(errors2.^2);
        MSE3(k)  = mean(errors3.^2);
        MSE4(k)  = mean(errors4.^2);
        MSE5(k)  = mean(errors5.^2);
        MSE6(k)  = mean(errors6.^2);

        RMSE1(k) = sqrt(MSE1(k));
        RMSE2(k) = sqrt(MSE2(k));
        RMSE3(k) = sqrt(MSE3(k));
        RMSE4(k) = sqrt(MSE4(k));
        RMSE5(k) = sqrt(MSE5(k));
        RMSE6(k) = sqrt(MSE6(k));

        MAE1(k) = mean(abs(errors1));
        MAE2(k) = mean(abs(errors2));
        MAE3(k) = mean(abs(errors3));
        MAE4(k) = mean(abs(errors4));
        MAE5(k) = mean(abs(errors5));
        MAE6(k) = mean(abs(errors6));

        % === r değeri ===
        r1(k) = corr(Ytest, Ypred1);
        r2(k) = corr(Ytest, Ypred2);
        r3(k) = corr(Ytest, Ypred3);
        r4(k) = corr(Ytest, Ypred4);
        r5(k) = corr(Ytest, Ypred5);
        r6(k) = corr(Ytest, Ypred6);

        % --- Her hedef için fold bazlı RMSE/MAE matrislerini sakla ---
    RMSE_all_tmp = [RMSE1 RMSE2 RMSE3 RMSE4 RMSE5 RMSE6];   % [K x 6]
    MAE_all_tmp  = [MAE1  MAE2  MAE3  MAE4  MAE5  MAE6];    % [K x 6]

    if t == 1
        % Front_PoA için
        RMSE_all_front = RMSE_all_tmp;
        MAE_all_front  = MAE_all_tmp;
    else
        % Rear_PoA için
        RMSE_all_rear = RMSE_all_tmp;
        MAE_all_rear  = MAE_all_tmp;
    end

        % --- Her hedef için fold bazlı RMSE/MAE matrislerini sakla ---
    RMSE_all_tmp = [RMSE1(:) RMSE2(:) RMSE3(:) RMSE4(:) RMSE5(:) RMSE6(:)];   % [K x 6]
    MAE_all_tmp  = [MAE1(:)  MAE2(:)  MAE3(:)  MAE4(:)  MAE5(:)  MAE6(:) ];  % [K x 6]

    if t == 1
        RMSE_all_front = RMSE_all_tmp;
        MAE_all_front  = MAE_all_tmp;
    else
        RMSE_all_rear  = RMSE_all_tmp;
        MAE_all_rear   = MAE_all_tmp;
    end
end      %  <-- bu senin t döngünün END’i


    % Son RF modelini sakla (feature importance için)
    RF_model{t} = reg4;

    %% ORTALAMA PERFORMANS (normalize ölçekte)
    RMSE_ort = [mean(RMSE1) mean(RMSE2) mean(RMSE3) ...
                mean(RMSE4) mean(RMSE5) mean(RMSE6)];

    MAE_ort  = [mean(MAE1) mean(MAE2) mean(MAE3) ...
                mean(MAE4) mean(MAE5) mean(MAE6)];

    r_ort    = [mean(r1) mean(r2) mean(r3) ...
                mean(r4) mean(r5) mean(r6)];

    RMSE_ort_all(t,:) = RMSE_ort;
    MAE_ort_all(t,:)  = MAE_ort;
    r_ort_all(t,:)    = r_ort;

    % Global tahminleri kaydet
    Ypred_all{t,1} = Yp1;
    Ypred_all{t,2} = Yp2;
    Ypred_all{t,3} = Yp3;
    Ypred_all{t,4} = Yp4;
    Ypred_all{t,5} = Yp5;
    Ypred_all{t,6} = Yp6;

end

  
%% 6) SCATTER GRAFİKLERİ (0–1200 ÖLÇEĞİNDE-DENORMALİZE)

modelTitles = {'1. LR','2. KNN','3. SVR','4. RF','5. XGBoost','6. MLP'};

% ---- A) Front_PoA için 6 scatter (2x3) ----
figure('Color','w');
for m = 1:numModels
    subplot(2,3,m)

    % Gerçek ve tahmin (gerçek ölçek)
    Y_real  = Y(:,1);
    Yp_real = Ypred_all{1,m} * sigmaY(1) + muY(1);

    scatter(Y_real, Yp_real, 12, ...
        'o', ...
        'MarkerFaceColor',[0 0.6 0], ...
        'MarkerEdgeColor',[0 0.4 0]);
    hold on

    xlim([0 1200]); ylim([0 1200]);
    set(gca,'XTick',0:200:1200,'YTick',0:200:1200);
    plot([0 1200],[0 1200],'r--','LineWidth',1.2);
    axis square; box on; grid on;

    xlabel('Actual Front\_PoA');
    ylabel('Predicted Front\_PoA');

    title(sprintf('%s\nRMSE=%.3f | MAE=%.3f | r=%.3f', ...
        modelTitles{m}, RMSE_ort_all(1,m), MAE_ort_all(1,m), r_ort_all(1,m)), ...
        'FontWeight','bold','FontSize',9);
end
sgtitle('Front\_PoA – 5-fold CV Predictions','FontWeight','bold');

% ---- B) Rear_PoA için 6 scatter (2x3) ----
figure('Color','w');
for m = 1:numModels
    subplot(2,3,m)

    Y_real  = Y(:,2);
    Yp_real = Ypred_all{2,m} * sigmaY(2) + muY(2);

    scatter(Y_real, Yp_real, 12, ...
        'o', ...
        'MarkerFaceColor',[0 0.6 0], ...
        'MarkerEdgeColor',[0 0.4 0]);
    hold on

    xlim([0 1200]); ylim([0 1200]);
    set(gca,'XTick',0:200:1200,'YTick',0:200:1200);
    plot([0 1200],[0 1200],'r--','LineWidth',1.2);
    axis square; box on; grid on;

    xlabel('Actual Rear\_PoA');
    ylabel('Predicted Rear\_PoA');

    title(sprintf('%s\nRMSE=%.3f | MAE=%.3f | r=%.3f', ...
        modelTitles{m}, RMSE_ort_all(2,m), MAE_ort_all(2,m), r_ort_all(2,m)), ...
        'FontWeight','bold','FontSize',9);
end
sgtitle('Rear\_PoA – 5-fold CV Predictions','FontWeight','bold');


%% 7.2 MAE BOXCHART (Front & Rear)

figure('Color','w','Position',[100 100 1200 450]);

% ---- Front_PoA MAE ----
subplot(1,2,1); hold on
for j = 1:numel(idxZoom)
    jj = idxZoom(j);
    boxchart(j*ones(K,1), MAE_all_front(:,jj), ...
        'BoxFaceColor', colorsZoom{j}, ...
        'MarkerColor',  colorsZoom{j}, ...
        'BoxWidth',     0.40, ...
        'LineWidth',    1.2, ...
        'MarkerSize',   8);
end
hold off

xlim([0.5 numel(idxZoom)+0.5]);
xticks(1:numel(idxZoom));
xticklabels(namesZoom);
ylabel('MAE');
title('Front\_PoA','FontWeight','bold');
set(gca,'Box','on','FontSize',12);
grid on

text(0.02, 0.95, sprintf('LR MAE \\approx %.3f (LR out)', MAE_ort_all(1,1)), ...
    'Units','normalized','FontSize',10,'Color',[0.2 0.2 0.2]);

% ---- Rear_PoA MAE ----
subplot(1,2,2); hold on
for j = 1:numel(idxZoom)
    jj = idxZoom(j);
    boxchart(j*ones(K,1), MAE_all_rear(:,jj), ...
        'BoxFaceColor', colorsZoom{j}, ...
        'MarkerColor',  colorsZoom{j}, ...
        'BoxWidth',     0.40, ...
        'LineWidth',    1.2, ...
        'MarkerSize',   8);
end
hold off

xlim([0.5 numel(idxZoom)+0.5]);
xticks(1:numel(idxZoom));
xticklabels(namesZoom);
ylabel('MAE');
title('Rear\_PoA','FontWeight','bold');
set(gca,'Box','on','FontSize',12);
grid on

text(0.02, 0.95, sprintf('LR MAE \\approx %.3f (LR out)', MAE_ort_all(2,1)), ...
    'Units','normalized','FontSize',10,'Color',[0.2 0.2 0.2]);

sgtitle('Front\_PoA & Rear\_PoA – MAE (5-fold boxplots)','FontWeight','bold');
