clc;
clear;
%%
inputs = {'GHI', 'DHI','Temperature_C',...
    'WindSpeed_mps','Testbed_Albedo','Reflector' ,...
    'hour_sin','hour_cos'};

%% 1) Veri okuma
data = readtable('bifacialdataset.xlsx');   % dosya adını düzenle

%% 2) Sıfırları silinecek sütunlar
cols = {'GHI','DHI'};

for i = 1:length(cols)
    colName = cols{i};
    zero_rows = data.(colName) == 0;
    data(zero_rows, :) = [];
end

%% 2) Giriş (X) değişkenleri
X = data{:, {'GHI', 'DHI','Temperature_C',...
    'WindSpeed_mps','Testbed_Albedo','Reflector' ,...
    'hour_sin','hour_cos'}};

% 'ArrayAzimuth_deg',, 'DNI','Testbed_Albedo','Reflector' ...

%% 3) Çıkış (Y) değişkenleri
% Y = data{:, {'Front_PoA', 'Rear_PoA'}};   % [N x 2]
% Y = data{:, {'Rear_PoA'}};
Y = data{:, {'Front_PoA'}};

%% 4) Girişleri normalize et

rng(1,'twister');   % veya rng(0);  Rastgeleliği sabitle
[X, ~, ~] = zscore(X);

%% 4) Random Forest (Bagging)
mdl = fitrensemble(X, Y, ...
    'Method','Bag', ...
    'NumLearningCycles',100, ...
    'Learners','tree');

%% SHAP
explainer = shapley(mdl, X);
results   = fit(explainer, X);
% results   = fit(explainer, X(1:100,:)); %az veri ile deneme


% 1) ShapleyValues
sv      = results.ShapleyValues;     % table
sv_vals = sv{:,:};

% 2) string → double / numeric ise direkt kullan
if isstring(sv_vals) || iscellstr(sv_vals)
    shap_values = str2double(sv_vals);
else
    shap_values = sv_vals;
end

[nRows, nCols] = size(shap_values);
d = numel(inputs);

%% Global önem
if nCols == d
    mean_abs_shap = mean(abs(shap_values), 1, 'omitnan');
elseif nRows == d
    mean_abs_shap = mean(abs(shap_values), 2, 'omitnan');
else
    error('shap_values boyutu (%d×%d) inputs uzunluğu (%d) ile uyuşmuyor.',nRows, nCols, d);
end

mean_abs_shap = mean_abs_shap(:);

%% Sırala
[sorted_shap, idx] = sort(mean_abs_shap, 'ascend');
sorted_names       = inputs(idx);

valid = ~isnan(sorted_shap);
sorted_shap  = sorted_shap(valid);
sorted_names = sorted_names(valid);

% hangi feature’ın ne kadar etkili olduğunu sayısal olarak da okuyabilirsin.
disp(table(sorted_names(:), sorted_shap(:),'VariableNames', {'Feature','MeanAbsSHAP'}));

%% Grafik
%% --- GLOBAL ÖNEM (BAR GRAFİĞİ) ---
figure('Color','w');
n_top = 8; % İncelemek istediğin değişken sayısı

% 1. SIRALAMA: MATLAB 'normal' eksende en son çizileni en üste koyar.
% Bu yüzden en büyük değerin en üstte görünmesi için listeyi KÜÇÜKTEN BÜYÜĞE diziyoruz.
[sorted_shap_plot, idx] = sort(sorted_shap(1:n_top), 'ascend'); 
sorted_names_plot = sorted_names(idx);

% 2. ÇİZİM
b = barh(sorted_shap_plot);
b.EdgeColor = 'none';
b.FaceColor = [0.2 0.4 0.8]; 

% 3. EKSEN VE ARALIK SABİTLEME (DÜZ EKSEN)
set(gca, 'YTick', 1:n_top, ...
         'YTickLabel', sorted_names_plot, ...
         'YDir', 'normal'); % Eksen düz (aşağıdan yukarı)

% 4. DİKEY ARALIKLARI MİLİMETRİK EŞİTLEME
ylim([0.5, n_top + 0.5]); 

% 5. GÖRSEL AYARLAR VE SIĞDIRMA
xlabel('mean (|SHAP value|) (average impact on model output magnitude)');

grid on; 
box on;
ax = gca;
ax.YGrid = 'on'; 
ax.GridLineStyle = '-';
ax.GridAlpha = 0.15;

% Pozisyon ve Font (30 punto için tam ayar)
set(ax, 'TickLabelInterpreter', 'none', 'FontSize', 30);

ylim([0.5, n_top + 0.5]); % Bar grafiğindeki boşluğu da siler

%% --- SHAP SUMMARY (büyükten küçüğe sıralı, renkli beeswarm) ---
shapM   = str2double(sv_vals(1:end,2:end));        % string → double

[nRows, nCols] = size(shapM);
d = numel(inputs);

% SHAP matrisini N×d formatına getir
if nCols == d
    shapM = shapM;          % N×d
elseif nRows == d
    shapM = shapM.';        % d×N → N×d
else
    error('SHAP boyut (%dx%d) feature sayısı (%d) ile uyumsuz.', nRows, nCols, d);
end

%
N = min(size(shapM,1), size(X,1));  % güvenli boyut

X_used = X(1:N,:);
shapM  = shapM(1:N,:);     % aynı hizaya getir

%%
% GLOBAL ÖNEM → sıralama için
global_imp = mean(abs(shapM), 1, 'omitnan');   % 1×d
[~, sort_idx] = sort(global_imp, 'descend');   % büyükten küçüğe

inputs_sorted = inputs(sort_idx);
shapM_sorted  = shapM(:, sort_idx);
X_sorted      = X_used(:, sort_idx);

% BEESWARM GRAFİĞİ
figure('Color','w');
hold on

for jj = 1:d
    sj = shapM_sorted(:, jj);    % N×1 SHAP
    xj = X_sorted(:, jj);        % N×1 raw feature value

    sj = sj(:);
    xj = xj(:);

    % jitter (y eksenine dağıt)
    yj = jj + 0.25*(rand(N,1)-0.5);

    % renk: normalize edilmiş feature value
    c  = normalize(xj, 'range');   % N×1 (0–1 arası)

    scatter(sj, yj, 5, c, 'filled', 'MarkerEdgeColor','none', 'MarkerFaceAlpha',0.7);
    
end

set(gca,'YTick',1:d, 'YTickLabel',inputs_sorted, 'YDir','reverse');

xlabel('SHAP value (impact on model output)');
grid on
box on

xline(0,'k--');

colormap(tablo)
cbar = colorbar;
cbar.Label.String = 'Feature value';

set(gca, 'TickLabelInterpreter', 'none', 'FontSize', 30);

ylim([0.5, n_top + 0.5]); 

%%
function cmap = tablo(m)
    if nargin < 1
        m = 256;
    end
    
  base = [
        0.00 0.40 1.00   % mavi (Low)
        0.40 0.00 1.00   % mor
        1.00 0.00 1.00   % pembe-mor
        1.00 0.20 0.60   % pembe
        1.00 0.00 0.20   % kırmızı (High)
    ];
    
    x  = linspace(0,1,size(base,1));
    xi = linspace(0,1,m);
    
    cmap = interp1(x, base, xi, 'linear');
end

%% EN ÖNEMLİ 2 ÖZELLİK İÇİN SHAP SCATTER GRAFİKLERİ
% (Figure 7a ve 7b tipinde)

% global_imp ve sort_idx zaten yukarıda hesaplandı:
% global_imp = mean(abs(shapM),1,'omitnan');
% [~, sort_idx] = sort(global_imp,'descend');

topK = 3;                          % ilk 2 özelliği çizelim
featIdx = sort_idx(1:topK);        % en önemli 2 feature’ın indeksleri

for k = 1:topK
    iFeat = featIdx(k);           % feature indeksi
    
    xk  = X_used(:, iFeat);       % feature değerleri
    shk = shapM(:, iFeat);        % SHAP değerleri
    
    figure
    % subplot(1,2,k);
    scatter(xk, shk, 10, 'filled');  % 10 → nokta boyutu
    grid on
    box on
    pbaspect([1 1 1])
    
    % eksen etiketleri
    xlabel(inputs{iFeat}, 'FontSize', 18, 'FontWeight','bold','Interpreter', 'none');
    ylabel(['SHAP value for ' inputs{iFeat}], 'FontSize', 18, 'FontWeight','bold','Interpreter', 'none');
    
    % title(sprintf('(%c) %s', 'a'+k-1, inputs{iFeat}),'FontSize', 18, 'FontWeight','bold','Interpreter', 'none');
    
end

%% ==============================================

featX   = 'DHI';
featCol = 'GHI';

ix  = find(strcmp(inputs, featX), 1);
ic  = find(strcmp(inputs, featCol), 1);

xk  = X_used(:, ix);    % x
shk = shapM(:, ix);     % y
ck  = X_used(:, ic);    % z

figure('Color','w','Position',[100 100 520 420]);
s = scatter(xk, shk, 10, ck, 'filled', 'MarkerEdgeColor','none', 'MarkerFaceAlpha',0.85);
grid on; 
box on;

% set(gca,'XScale','log');   % <<< X ekseni logaritmik

xlabel(featX, 'FontSize',14,'Interpreter','none');
ylabel(['SHAP value for ' featX], 'FontSize',14,'Interpreter','none');

colormap(parula);
cb = colorbar;
cb.Label.String = featCol;
cb.Label.FontSize = 12;
cb.Label.Interpreter = 'none';

% ylim([-0.1 0.1]);

% 0 çizgisi (güzel durur)
yline(0,'--','Color',[0.6 0.6 0.6],'LineWidth',0.6);


%% ----------------------------  
a   = 'GHI';
b   = 'Gmax';

ia  = find(strcmp(inputs, a), 1);
ib  = find(strcmp(inputs, b), 1);

ax  = X_used(:, ia);
ay = shapM(:, ia);

bx  = X_used(:, ib);
by = shapM(:, ib);


% subplot(1,2,1);
scatter(ax, ay, 10, 'filled');
grid on; 
box on;
pbaspect([1 1 1])

% eksen etiketleri
xlabel(a, 'FontSize', 18, 'Interpreter', 'none');
ylabel(['SHAP value for ' a], 'FontSize', 18, 'Interpreter', 'none');
 


% subplot(1,2,2);
% scatter(bx, by, 10, 'filled');
% grid on; 
% box on;
% pbaspect([1 1 1])
% 
% % eksen etiketleri
% xlabel(b, 'FontSize', 18, 'Interpreter', 'none');
% ylabel(['SHAP value for ' b], 'FontSize', 18, 'Interpreter', 'none');
