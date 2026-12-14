function Result = MY_KNN(Training_data, Training_label, input_data, k)
% MY_KNN: 유클리디안 거리 기반 사용자 정의 KNN 분류 함수 (강의자료 p.46 참고)
% 입력:
%   Training_data  - 학습 데이터 특징 행렬 (N x D)
%   Training_label - 학습 데이터 정답 벡터 (N x 1)
%   input_data     - 평가 데이터 특징 행렬 (M x D) 또는 단일 행 벡터 (1 x D)
%   k              - 최근접 이웃 개수
% 출력:
%   Result         - 예측된 클래스 레이블 벡터 (M x 1)

num_test = size(input_data, 1);
num_train = length(Training_label);
Result = zeros(num_test, 1);

for id = 1:1:num_test
    tmp_data = input_data(id, :); % 평가 데이터 1개 가져오기

    % 학습 데이터와 평가 데이터 간의 유클리디안 거리 계산
    u_dis = zeros(num_train, 1);
    for i = 1:1:num_train
        u_dis(i, 1) = sqrt(sum((Training_data(i, :) - tmp_data).^2));
    end

    % 거리를 오름차순으로 정렬하여 가장 가까운 k개 인덱스 추출
    [~, s_i] = sort(u_dis, 'ascend');
    k_idx = s_i(1:k);

    % k개 이웃의 그룹 확인 후 최빈값으로 분류 (동점 시 가장 작은 값 선택)
    k_group = Training_label(k_idx, 1);
    Result(id, 1) = mode(k_group);
end
end
