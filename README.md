# k8s-ml-inference-lab

Учебная лабораторная работа по дисциплине **«Автоматизация машинного обучения»** (магистратура, направление «Прикладная информатика: Инженерия искусственного интеллекта»).

Цель — закрепить базовые концепции Kubernetes на примере ML-сервиса инференса: `Namespace`, `Pod`, `Deployment`, `Service`, манифесты, `kubectl`, масштабирование и обновление. Лабораторная выполняется в три этапа: от заглушки на `lorem` до реальной модели.

## Предварительные требования
| Инструмент | Версия | Назначение |
|---|---|---|
| Docker Desktop | 4.x | Сборка образа + локальный кластер Kubernetes |
| `kubectl` | 1.28+ | Управление кластером |
| Python | 3.11+ | Локальный запуск приложения |
| `curl` / Postman | — | Проверка API |

**Основной сценарий — Windows + Docker Desktop:** включите встроенный кластер
Kubernetes (Settings → Kubernetes → Enable Kubernetes) и дождитесь статуса
`Ready`:

```bash
kubectl get nodes
```
**Для Linux (ноутбуки без Docker Desktop)** используется minikube:
```bash
minikube start --driver=docker
```
Отличий для minikube ровно два: загрузка образа в кластер (```minikube image load```) и доступ к сервису (```minikube service``` или ```port-forward```).

## Структура репозитория
```text
k8s-ml-inference-lab/
├── README.md
├── stages/
│   ├── 01-lorem/
│   │   ├── app/
│   │   │   ├── main.py
│   │   │   ├── requirements.txt
│   │   │   └── Dockerfile
│   │   └── k8s/
│   │       ├── namespace.yaml
│   │       ├── deployment.yaml
│   │       └── service.yaml
│   ├── 02-size-param/
│   └── 03-titanic/
└── docs/
    └── kubectl-cheatsheet.md
```
Каждый этап — самостоятельный каталог: своё приложение, свой Dockerfile, свои манифесты. Имя репозитория не привязано к конкретному заданию, поэтому новые задания добавляются как новые этапы.
**Пространство имён**. Каждый студент работает в своём namespace: ml-inference-studentNN (NN — порядковый номер по списку). Замените NN во всех командах на свой номер.

## Этапы
| Этап | Версия образа | Что добавляется | Что закрепляется в K8s |
|---|---|---|---|
|1|inference-api:v1.0|FastAPI + заглушка lorem, эндпоинт /infer без параметров|Namespace, Deployment, Pod, Service, port-forward, scale, rollout
|2|inference-api:v2.0|Параметр size (sentence / paragraph / text)|Обновление образа, kubectl set image, rollout undo
|3|inference-api:v3.0|Реальная модель по варианту (пример — «Титаник»)|Та же инфраструктура, меняется только контейнер

Архитектура K8s на всех этапах не меняется — меняется только образ и API. Это ключевой методический момент: инфраструктура стабильна, приложение эволюционирует.

## Быстрый старт (этап 1) 
```bash
# 1. Локальная проверка приложения (по желанию)
python3 -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r stages/01-lorem/app/requirements.txt
uvicorn main:app --app-dir stages/01-lorem/app
# проверка: http://localhost:8000/health

# 2. Сборка образа
cd stages/01-lorem/app
docker build -t inference-api:v1.0 .

# 3. Развёртывание
kubectl apply -f ../k8s/namespace.yaml
kubectl apply -f ../k8s/deployment.yaml
kubectl apply -f ../k8s/service.yaml

# 4. Проверка
kubectl get all -n ml-inference-studentNN
curl http://localhost/infer
```

## Обновление до v2.0

Из корня репозитория соберите образ и примените новый манифест Deployment.
Namespace и Service создаются при первом развёртывании. Встроенный кластер
Docker Desktop с kubeadm использует локальные образы. Для minikube после сборки
выполните `minikube image load inference-api:v2.0`.

```powershell
docker build -t inference-api:v2.0 stages/02-size-param/app
kubectl apply -f stages/02-size-param/k8s/deployment.yaml
kubectl rollout status deployment/inference-api -n ml-inference-student01
kubectl rollout history deployment/inference-api -n ml-inference-student01

curl.exe http://localhost/health
curl.exe "http://localhost/infer?size=sentence"
curl.exe "http://localhost/infer?size=paragraph"
curl.exe "http://localhost/infer?size=text"
```

`/infer` без `size` возвращает одну фразу. Допустимые значения параметра:
`sentence`, `paragraph`, `text`. Для любого другого значения API возвращает HTTP 422.
Проба готовности проверяет `/health` на порту 8000. В minikube можно открыть
сервис локально командой `kubectl port-forward -n ml-inference-student01 svc/inference-api 8080:80`
и выполнять запросы через `http://localhost:8080`.

Для кластера k3d импортируйте каждый собранный образ перед его развёртыванием,
например `k3d image import inference-api:v2.0 --cluster amo-lab6 --mode direct`.
При сопоставлении `127.0.0.1:18087:80@loadbalancer` запросы выполняются через
`http://127.0.0.1:18087`.

## Вариант А — прогноз выживания на «Титанике»

В `stages/03-titanic` находятся обучающий скрипт, обученная модель
`app/model.pkl`, FastAPI и манифесты v3.0. У модели шесть исходных признаков
(`Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`). Пол кодируется через
`pandas.get_dummies`. Если `Age` отсутствует или равен `null`, сервис
подставляет медиану обучающей выборки. Метка `survived` получается по
порогу 0,5 для `survival_probability`.

Для сборки можно использовать сохранённую модель. Для повторного обучения
передайте в скрипт локальный Titanic `train.csv` с колонкой `Survived` и шестью
признаками. В лабораторной использован файл `lab1/titanic_train.csv` из рабочей
папки курса. Команды запускаются из корня репозитория.

```powershell
python -m pip install -r stages/03-titanic/app/requirements.txt
python stages/03-titanic/app/train.py ../../lab1/titanic_train.csv
docker build -t inference-api:v3.0 stages/03-titanic/app

# Для локального кластера k3d amo-lab6 и расположения репозитория из лабораторной
../res/k3d.exe image import inference-api:v3.0 --cluster amo-lab6 --mode direct
$env:KUBECONFIG = (Resolve-Path ../res/kubeconfig-k3d.yaml).Path
kubectl apply -f stages/03-titanic/k8s/namespace.yaml
kubectl apply -f stages/03-titanic/k8s/service.yaml -f stages/03-titanic/k8s/deployment.yaml
kubectl rollout status deployment/inference-api -n ml-inference-student01

Invoke-RestMethod http://127.0.0.1:18087/health
$passenger = @{Pclass=1; Sex='female'; Age=29; SibSp=0; Parch=0; Fare=80} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:18087/predict -Method Post -ContentType 'application/json' -Body $passenger
```
