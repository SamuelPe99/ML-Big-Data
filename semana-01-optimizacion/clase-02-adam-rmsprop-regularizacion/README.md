# Clase 2 · ¿Cómo aprende un modelo?

**Machine Learning y Razonamiento Aproximado · Maestría** · 40 a 50 minutos

- Ejecuta las celdas de arriba hacia abajo.
- Mueve los controles y vuelve a ejecutar la celda.
- Los datos de viviendas son inventados, solo para aprender.

**Pregunta:** ¿cómo encuentra el modelo buenos valores sin probar todas las combinaciones?

**Para ejecutar:** copia cada bloque de código en orden en una misma sesión (el primero prepara todo) o [abre el cuaderno en Colab](https://colab.research.google.com/github/SamuelPe99/ML-Big-Data/blob/main/semana-01-optimizacion/clase-02-adam-rmsprop-regularizacion/00_introduccion_gradiente.ipynb).

**Código: Preparación (ejecutar una sola vez)**

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from IPython.display import display
import pandas as pd

x = np.linspace(0, 1, 11)
y = np.array([0.67, 0.52, 0.80, 0.96, 1.04, 1.45, 1.32, 1.68, 1.82, 2.04, 2.44])
X = np.column_stack([x, np.ones_like(x)])
theta_star = np.linalg.lstsq(X, y, rcond=None)[0]
H = (2/len(y)) * X.T @ X
eta_lim = 2 / np.linalg.eigvalsh(H).max()

plt.style.use('dark_background')
plt.rcParams.update({'figure.facecolor':'#111820','axes.facecolor':'#111820',
                     'font.size':11,'axes.grid':True,'grid.alpha':0.18,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#e3e9f0','xtick.color':'#cbd5e1',
                     'ytick.color':'#cbd5e1','savefig.facecolor':'#111820'})
CYAN='#54c8f5'; GREEN='#50df9b'; GOLD='#ffca59'; RED='#ff8188'; WHITE='#f3f6f9'
def loss(w,b):
    return np.mean((w*x+b-y)**2)
def grad(w,b):
    e=w*x+b-y
    return np.array([2*np.mean(e*x),2*np.mean(e)])
def plot_data(ax):
    ax.scatter(x, y, s=64, c=WHITE, edgecolor='#111820', linewidth=0.8,
               zorder=5,label='Observaciones simuladas')
    ax.set(xlabel='Tamaño normalizado (0 = 40 m²; 1 = 160 m²)',
           ylabel='Precio (× 100 000 USD)',xlim=(-.05,1.05),ylim=(-.15,3.8))
def line(ax,w,b,color=CYAN,label=None,ls='-'):
    ax.plot(x,w*x+b,color=color,lw=2.7,ls=ls,label=label)
def show():
    plt.tight_layout()
    plt.show()
def surface(wmin=-.8,wmax=3.8,bmin=-.7,bmax=1.9,n=100):
    ws,bs=np.meshgrid(np.linspace(wmin,wmax,n),np.linspace(bmin,bmax,n))
    zs=np.mean((ws[...,None]*x+bs[...,None]-y)**2,axis=-1)
    return ws,bs,zs
def style3d(ax):
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.set_pane_color((.075,.10,.14,1))
        axis._axinfo['grid'].update(color=(.53,.63,.70,.19),linewidth=.6)
    ax.tick_params(labelsize=9)

def axes3(title):
    fig=plt.figure(figsize=(9,6.5))
    ax=fig.add_subplot(111,projection='3d',computed_zorder=False)
    style3d(ax)
    ax.set_box_aspect((1.25,1,.82))
    ax.set_title(title,pad=16)
    ax.set_xlabel('Peso w',labelpad=9); ax.set_ylabel('Sesgo b',labelpad=9)
    ax.set_zlabel('MSE',labelpad=0)
    ax.text2D(.01,.47,'Altura: MSE',transform=ax.transAxes,rotation=90,va='center',color=WHITE,fontsize=10)
    ax.view_init(elev=30,azim=-132)
    return fig,ax
def wire(ax,ws,bs,zs):
    pts=np.stack([ws,bs,zs],axis=-1)
    segs=[]
    for grid in (pts,pts.transpose(1,0,2)):
        for row in grid[::5]:
            segs.extend(np.stack([row[:-1],row[1:]],axis=1))
    segs=np.asarray(segs)
    col=cm.viridis(Normalize(zs.min(),zs.max())(segs[:,:,2].mean(axis=1)))
    ax.add_collection3d(Line3DCollection(segs,colors=col,linewidths=.85,alpha=.85,zorder=1))
    ax.auto_scale_xyz(ws,bs,zs)
def trajectory(w,b,eta,n):
    path=[np.array([w,b],float)]
    for _ in range(n):
        nxt=path[-1]-eta*grad(*path[-1])
        path.append(nxt)
    return np.array(path),np.array([loss(*p) for p in path])
print('Preparación lista:',len(x),'observaciones simuladas.')
```

## 1 · Los datos

Cada punto es una vivienda: tamaño ($x$) y precio ($y$).

**Observa:** ¿están todos sobre una misma recta?

**Código: 01 · Visualizar los datos**

```python
fig,ax=plt.subplots(figsize=(9,5))
plot_data(ax)
ax.set_title('Datos de entrenamiento: tamaño y precio')
ax.set_ylim(0,2.8)
ax.legend(loc='upper left')
show()
```

## 2 · El modelo: peso y sesgo


```math
\hat y = wx+b
```


- $w$: inclina la recta.
- $b$: la sube o la baja.

**Prueba:** cambia primero $w$ y luego $b$ hasta acercarte a los datos.

**Código: 02 · Ajustar manualmente w y b**

```python
w = 0.4
b = 0.3
fig,ax=plt.subplots(figsize=(9,5))
plot_data(ax); line(ax,w,b)
lo=min(-.15,float((w*x+b).min())-.1); hi=max(2.8,float((w*x+b).max())+.2)
ax.set_ylim(lo,hi)
ax.set_title(f'Predicción: ŷ = {w:.2f}x + ({b:.2f})',pad=16)
ax.text(.02,.96,f'Peso w = {w:.2f}     Sesgo b = {b:.2f}',transform=ax.transAxes,
        va='top',color=CYAN,fontsize=12)
show()
```

## 3 · El error de cada punto


```math
e_i=\hat y_i-y_i
```


Es la distancia entre la predicción y el dato real.

**Prueba:** busca un error positivo y uno negativo.

**Código: 03 · Ver errores y seleccionar una observación**

```python
w = 1.0
b = 0.5
i = 4
yp=w*x+b
fig,ax=plt.subplots(figsize=(9,5))
plot_data(ax); line(ax,w,b,label='Predicción')
ax.vlines(x,y,yp,color=GOLD,linestyle='--',linewidth=1.4,label='Errores')
ax.plot(x[i],yp[i],'o',color=CYAN,ms=9,zorder=7)
ax.scatter(x[i],y[i],s=120,facecolors='none',edgecolors=GOLD,lw=2,zorder=8)
ax.set_ylim(min(-.2,float(yp.min())-.2),max(2.9,float(yp.max())+.2))
ax.set_title(f'Observación {i+1}: error = {yp[i]-y[i]:+.3f}')
ax.legend(loc='upper left')
show()
print(f'Valor observado = {y[i]:.3f}; predicción = {yp[i]:.3f}; residual = {yp[i]-y[i]:+.3f}')
```

## 4 · La pérdida

Resume todos los errores en un número (error cuadrático medio):


```math
J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(wx_i+b-y_i)^2
```


Entrenar es hacer este número lo más pequeño posible.

**Código: 04 · Calcular y visualizar la pérdida**

```python
w = 1.0
b = 0.5
sq=(w*x+b-y)**2
fig,ax=plt.subplots(figsize=(9,4.7))
ax.bar(np.arange(1,len(x)+1),sq,color=CYAN,alpha=.85)
ax.axhline(sq.mean(),color=GOLD,lw=2.5,ls='--',label=f'Media (MSE) = {sq.mean():.4f}')
ax.set(xlabel='Número de observación',ylabel='Error al cuadrado',title='De los errores individuales a la pérdida')
ax.set_xticks(np.arange(1,len(x)+1))
ax.legend()
show()
print(f'MSE = {loss(w,b):.5f} | RMSE = {np.sqrt(loss(w,b))*100000:,.0f} USD (sobre entrenamiento)')
```

## 5 · Pérdida según el peso

Dejamos $b$ fijo y probamos distintos $w$. La curva tiene forma de U.

**Prueba:** cambia $b$. ¿El mejor $w$ sigue igual?

**Código: 05 · Explorar una función de pérdida de una variable**

```python
b_fijo = 0.5
w_actual = 0.4
wopt=np.dot(x,y-b_fijo)/np.dot(x,x)
ws=np.linspace(min(-1.2,w_actual-.3,wopt-.3),max(4.2,w_actual+.3,wopt+.3),300)
fig,ax=plt.subplots(figsize=(9,5))
ax.plot(ws,[loss(w,b_fijo) for w in ws],color=CYAN,lw=3)
ax.scatter(w_actual,loss(w_actual,b_fijo),s=110,color=WHITE,zorder=5,label='Peso actual')
ax.scatter(wopt,loss(wopt,b_fijo),s=125,marker='*',color=GREEN,zorder=6,label='Mínimo con b fijo')
ax.set(xlabel='Peso w (parámetro)',ylabel='Pérdida J(w, b fijo)',title=f'Curva de pérdida para b = {b_fijo:.2f}')
ax.legend()
show()
print(f'Pérdida actual: {loss(w_actual,b_fijo):.5f} | mínimo con b fijo: w = {wopt:.4f}')
```

## 6 · La derivada: hacia dónde moverse


```math
\frac{\partial J}{\partial w}=\frac{2}{n}\sum_i (wx_i+b-y_i)\,x_i
```


- Positiva: hay que bajar $w$.
- Negativa: hay que subir $w$.
- Cero: estamos en el fondo de la curva.

**Código: 06 · Visualizar derivada y dirección de descenso**

```python
w_actual = 0.4
b_fijo = 0.5
v=loss(w_actual,b_fijo); d=grad(w_actual,b_fijo)[0]
wopt=np.dot(x,y-b_fijo)/np.dot(x,x)
ws=np.linspace(min(-1.2,wopt-.5),max(4.2,wopt+.5),300)
fig,ax=plt.subplots(figsize=(9,5))
ax.plot(ws,[loss(w,b_fijo) for w in ws],color=CYAN,lw=3,label='Pérdida')
t=np.linspace(w_actual-.65,w_actual+.65,50)
ax.plot(t,v+d*(t-w_actual),color=GOLD,lw=2,ls='--',label=f'Tangente: pendiente {d:+.3f}')
ax.scatter(w_actual,v,color=WHITE,s=90,zorder=5)
ax.scatter(wopt,loss(wopt,b_fijo),marker='*',s=130,color=GREEN,label='Mínimo')
if abs(d)>1e-8:
    s=np.sign(d)
    ax.annotate('∂J/∂w',xy=(w_actual+s*.55,.13),xytext=(w_actual,.13),
                xycoords=ax.get_xaxis_transform(),textcoords=ax.get_xaxis_transform(),
                color=RED,ha='center',va='bottom',arrowprops=dict(arrowstyle='->',color=RED,lw=2))
    ax.annotate('−∂J/∂w',xy=(w_actual-s*.55,.05),xytext=(w_actual,.05),
                xycoords=ax.get_xaxis_transform(),textcoords=ax.get_xaxis_transform(),
                color=GREEN,ha='center',va='bottom',arrowprops=dict(arrowstyle='->',color=GREEN,lw=2))
ax.set(xlabel='Peso w',ylabel='Pérdida',title='Sensibilidad local: derivada respecto al peso')
ax.legend(loc='upper right')
show()
print(f'J = {v:.5f}; ∂J/∂w = {d:+.5f}; derivada negativa = {-d:+.5f}')
print('Para un paso suficientemente pequeño, conviene', 'aumentar w.' if d<0 else 'disminuir w.' if d>0 else 'no cambiar w.')
```

## 7 · Dos parámetros: una superficie

Ahora movemos $w$ y $b$ a la vez. La altura es la pérdida y la estrella verde es el mínimo.

**Prueba:** lleva el punto blanco hasta el valle.

**Código: 07 · Visualizar la superficie 3D de pérdida**

```python
w = 0.4
b = 0.3
azimut = -130
ws,bs,zs=surface()
fig,ax=axes3('La pérdida como superficie de los parámetros w y b')
wire(ax,ws,bs,zs)
ax.scatter(w,b,loss(w,b),s=125,color=WHITE,depthshade=False,zorder=5,label='Modelo actual')
ax.scatter(*theta_star,loss(*theta_star),s=155,c=GREEN,marker='*',depthshade=False,zorder=6,label='Mínimo global')
ax.view_init(elev=30,azim=azimut); ax.legend(loc='upper left')
plt.show()
print(f'Actual: w={w:.3f}, b={b:.3f}, MSE={loss(w,b):.5f}')
print(f'Óptimo: w={theta_star[0]:.3f}, b={theta_star[1]:.3f}, MSE={loss(*theta_star):.5f}')
```

## 8 · El gradiente

Es la derivada de cada parámetro, juntas:


```math
\nabla J=\begin{bmatrix}\dfrac{\partial J}{\partial w}\\[6pt]\dfrac{\partial J}{\partial b}\end{bmatrix}
```


- $\nabla J$ apunta hacia donde la pérdida sube (flecha roja).
- $-\nabla J$ apunta hacia donde baja (flecha amarilla).

**Prueba:** aleja y acerca el punto al valle. ¿Cómo cambia la flecha?

**Código: 08 · Mover el punto y visualizar el vector gradiente**

```python
w = 0.4
b = 0.3
g=grad(w,b); norm=np.linalg.norm(g); scale=.18
ws,bs,zs=surface(-1.2,4.2,-1.3,2.7)
fig,ax=plt.subplots(figsize=(10,6))
levels=loss(*theta_star)+np.geomspace(.003,7,20)
c=ax.contourf(ws,bs,zs,levels=np.r_[loss(*theta_star),levels, max(zs.max()+.01,levels[-1]+.01)],cmap='viridis',alpha=.72)
ax.contour(ws,bs,zs,levels=levels,colors='#cbd5e1',linewidths=.5,alpha=.5)
fig.colorbar(c,ax=ax,label='MSE')
ax.scatter(w,b,s=85,c=WHITE,zorder=6,label='Modelo actual')
ax.scatter(*theta_star,s=145,c=GREEN,marker='*',zorder=6,label='Mínimo global')
if norm>1e-10:
    ax.quiver(w,b,*g,angles='xy',scale_units='xy',scale=1/scale,color=RED,width=.008,zorder=7,label='Gradiente ∇J')
    ax.quiver(w,b,*(-g),angles='xy',scale_units='xy',scale=1/scale,color=GOLD,width=.008,zorder=7,label='Gradiente negativo −∇J')
ax.set(xlabel='Peso w',ylabel='Sesgo b',title='Vista superior: variación de la pérdida en dos direcciones')
ax.set_aspect('equal',adjustable='box')
ax.legend(loc='upper right',fontsize=9)
show()
print(f'∂J/∂w = {g[0]:+.5f}; ∂J/∂b = {g[1]:+.5f}')
print(f'∇J = {np.round(g,5)}; −∇J = {np.round(-g,5)}; norma = {norm:.5f}')
```

## 9 · De dónde salen los números

La tabla muestra el cálculo dato por dato. La suma de las dos últimas columnas es el gradiente.

**Código: 09 · Inspeccionar el cálculo del gradiente**

```python
w = 0.4
b = 0.3
e=w*x+b-y
tabla=pd.DataFrame({'x':x,'y real':y,'ŷ':w*x+b,'e=ŷ−y':e,'e²':e**2,
                    'aporta a ∂J/∂w':2*e*x/len(x),'aporta a ∂J/∂b':2*e/len(x)})
display(tabla.round(5))
print('MSE:',round(np.mean(e**2),6))
print('Sumas de contribuciones:',np.round(grad(w,b),6))
h=1e-5
gn=np.array([(loss(w+h,b)-loss(w-h,b))/(2*h),(loss(w,b+h)-loss(w,b-h))/(2*h)])
print('Aproximación numérica por diferencias finitas:',np.round(gn,6))
```

## 10 · Un paso de entrenamiento


```math
\theta_{\text{nuevo}}=\theta-\eta\,\nabla J(\theta)
```


- $\theta$: los parámetros ($w$ y $b$).
- $\eta$: tasa de aprendizaje, el tamaño del paso.

**Prueba:** cambia $\eta$ y compara la pérdida antes y después.

**Código: 10 · Dar un único paso de entrenamiento**

```python
w = 0.4
b = 0.3
eta = 0.2
p0=np.array([w,b]); g=grad(w,b); p1=p0-eta*g
wmin=min(-1.,w,p1[0]-.2); wmax=max(4.,w,p1[0]+.2)
bmin=min(-1.,b,p1[1]-.2); bmax=max(2.3,b,p1[1]+.2)
ws,bs,zs=surface(wmin,wmax,bmin,bmax)
fig,ax=plt.subplots(figsize=(9,5.5))
levels=loss(*theta_star)+np.geomspace(.005,max(zs.max(),.01),23)
ax.contour(ws,bs,zs,levels=levels,colors='#75b0b0',alpha=.75)
ax.scatter(*p0,c=WHITE,s=100,label='Antes',zorder=5)
ax.scatter(*p1,c=GOLD,s=100,label='Después',zorder=5)
ax.annotate('',xy=p1,xytext=p0,arrowprops=dict(arrowstyle='->',color=GOLD,lw=3))
ax.scatter(*theta_star,c=GREEN,s=120,marker='*',label='Mínimo')
ax.set(xlabel='Peso w',ylabel='Sesgo b',title='Una actualización: θ ← θ − η∇J')
ax.set_aspect('equal',adjustable='box'); ax.legend()
show()
print(f'Antes: {p0.round(4)} | MSE = {loss(*p0):.5f}')
print(f'Gradiente: {g.round(4)} | Paso: {(-eta*g).round(4)}')
print(f'Después: {p1.round(4)} | MSE = {loss(*p1):.5f}')
```

## 11 · Muchos pasos

El modelo calcula el gradiente, avanza y repite.

Fija los valores en la siguiente celda y luego ejecuta 11A, 11B y 11C.

**Código: 11 · Elegir los parámetros iniciales y la iteración**

```python
w_inicial = 0.4
b_inicial = 0.3
tasa = 0.55
iteracion_visible = 15
p_hist,loss_hist=trajectory(w_inicial,b_inicial,tasa,120)
k=int(iteracion_visible)
print(f'Iteración {k}: w={p_hist[k,0]:.5f}, b={p_hist[k,1]:.5f}, MSE={loss_hist[k]:.6f}')
print(f'Norma del gradiente: {np.linalg.norm(grad(*p_hist[k])):.6f}')
```

**Código: 11A · Ver el recorrido 3D hacia el mínimo**

```python
ws,bs,zs=surface(min(-.8,p_hist[:k+1,0].min()-.15),max(3.8,p_hist[:k+1,0].max()+.15),
                 min(-.7,p_hist[:k+1,1].min()-.15),max(1.9,p_hist[:k+1,1].max()+.15))
fig,ax=axes3(f'11A · Trayectoria sobre la superficie (paso {k})')
wire(ax,ws,bs,zs)
ax.plot(p_hist[:k+1,0],p_hist[:k+1,1],loss_hist[:k+1],color=WHITE,lw=2.8,marker='o',ms=3,zorder=8)
ax.scatter(*p_hist[0],loss_hist[0],c=GOLD,s=95,depthshade=False,zorder=9,label='Inicio')
ax.scatter(*p_hist[k],loss_hist[k],c=CYAN,s=110,depthshade=False,zorder=10,label=f'Paso {k}')
ax.scatter(*theta_star,loss(*theta_star),c=GREEN,s=160,marker='*',depthshade=False,zorder=11,label='Mínimo')
ax.legend(loc='upper left')
plt.show()
```

### 11B · Cómo cambia la recta

Amarilla: inicio. Azul: paso elegido. Verde: mejor ajuste.

**Código: 11B · Ver cómo se ajusta la recta**

```python
fig,ax=plt.subplots(figsize=(9,5))
plot_data(ax)
line(ax,*p_hist[0],color=GOLD,label='Inicio',ls=':')
line(ax,*theta_star,color=GREEN,label='Óptimo de entrenamiento',ls='--')
line(ax,*p_hist[k],color=CYAN,label=f'Paso {k}')
ax.set_title(f'Modelo en el paso {k} | MSE = {loss_hist[k]:.5f}')
ax.legend(loc='upper left')
show()
```

### 11C · Cómo baja la pérdida

Una pérdida baja aquí no asegura buenas predicciones con datos nuevos.

**Código: 11C · Ver la pérdida por iteración**

```python
fig,ax=plt.subplots(figsize=(9,4.8))
ax.plot(np.arange(k+1),loss_hist[:k+1],color=CYAN,lw=2.8,marker='o',ms=3)
ax.axhline(loss(*theta_star),color=GREEN,ls='--',label='Mínimo de entrenamiento')
ax.scatter(k,loss_hist[k],c=GOLD,s=90,zorder=5)
ax.set(xlabel='Número de actualizaciones',ylabel='Pérdida MSE',title='Curva de aprendizaje')
ax.set_xlim(-.5,max(k+.5,1)); ax.legend()
show()
```

## 12 · La tasa de aprendizaje

- Muy pequeña: avanza lento.
- Adecuada: llega rápido.
- Muy grande: rebota o se aleja.

En este problema converge si $0<\eta<2/\lambda_{max}(H)$; la última línea muestra ese límite.

**Código: 12 · Comparar tres tasas de aprendizaje**

```python
w0 = 0.4
b0 = 0.3
eta_pequena = 0.02
eta_media = 0.55
eta_grande = 0.84
n = 45
fig,ax=plt.subplots(figsize=(9,5))
for eta,col,tag in [(eta_pequena,GOLD,'Pequeña'),(eta_media,GREEN,'Intermedia'),(eta_grande,RED,'Grande')]:
    _,ls=trajectory(w0,b0,eta,n)
    ax.semilogy(np.arange(n+1),ls,color=col,lw=2.5,label=f'{tag}: η={eta:.3f}')
ax.axhline(loss(*theta_star),ls='--',color=WHITE,alpha=.6,label='Mínimo global')
ax.set(xlabel='Iteración',ylabel='MSE (escala logarítmica)',title='Mismo modelo, distinta tasa de aprendizaje')
ax.legend()
show()
print(f'Umbral de convergencia teórico para estos datos: η < {eta_lim:.4f}')
```

## 13 · Tres parámetros


```math
\hat y=w_1x_1+w_2x_2+b
```


Con dos entradas (tamaño y características) ya no ajustamos una recta, sino un plano.

**Código: 13 · Preparar un modelo con dos características**

```python
rng=np.random.default_rng(32)
x1=rng.uniform(0,1,45); x2=rng.uniform(0,1,45)
y2=.35+1.5*x1+.75*x2+rng.normal(0,.09,45)
A=np.column_stack([x1,x2,np.ones_like(x1)])
opt2=np.linalg.lstsq(A,y2,rcond=None)[0]
H2=2*A.T@A/len(y2)
def loss2(p): return np.mean((A@np.asarray(p)-y2)**2)
def grad2(p): return 2*A.T@(A@np.asarray(p)-y2)/len(y2)
print('Datos nuevos:',A.shape[0],'observaciones; 2 características + sesgo.')
```

**Código: 13A · Ajustar el plano con tres parámetros**

```python
w1 = 0.8
w2 = 0.3
b = 0.3
azimut = -125
u,v=np.meshgrid(np.linspace(0,1,20),np.linspace(0,1,20))
fig=plt.figure(figsize=(9,6.5)); ax=fig.add_subplot(111,projection='3d')
style3d(ax)
ax.scatter(x1,x2,y2,c=WHITE,s=28,depthshade=False,label='Datos')
ax.plot_surface(u,v,w1*u+w2*v+b,color=CYAN,alpha=.40,edgecolor='#6ec7d5',linewidth=.3)
ax.set(xlabel='Tamaño x₁',ylabel='Característica x₂',zlabel='Precio (× 100 000 USD)',title='Modelo lineal con dos entradas: plano de predicción')
ax.view_init(elev=26,azim=azimut); ax.legend()
plt.show()
print(f'MSE = {loss2([w1,w2,b]):.5f}')
```

## 14 · Gradiente de tres componentes


```math
\nabla J=\begin{bmatrix}\frac{2}{n}\sum_i e_ix_{i1}\\[4pt]\frac{2}{n}\sum_i e_ix_{i2}\\[4pt]\frac{2}{n}\sum_i e_i\end{bmatrix}
```


Cada superficie de la gráfica une puntos con la misma pérdida.

**Código: 14 · Visualizar un gradiente de tres componentes**

```python
w1 = 0.8
w2 = 0.3
b = 0.3
azimut = -125
p=np.array([w1,w2,b]); g=grad2(p)
ev,Q=np.linalg.eigh(H2/2)
a,t=np.meshgrid(np.linspace(0,np.pi,25),np.linspace(0,2*np.pi,42))
sphere=np.stack([np.sin(a)*np.cos(t),np.sin(a)*np.sin(t),np.cos(a)],axis=-1)
fig=plt.figure(figsize=(9,6.5)); ax=fig.add_subplot(111,projection='3d',computed_zorder=False)
style3d(ax)
for delta,color in [(.04,GREEN),(.18,CYAN)]:
    ell=opt2+(sphere*np.sqrt(delta/ev))@Q.T
    ax.plot_wireframe(ell[...,0],ell[...,1],ell[...,2],rstride=3,cstride=4,color=color,alpha=.65,lw=.9)
    ax.plot([],[],[],color=color,label=f'Nivel MSE = {loss2(opt2)+delta:.3f}')
ax.scatter(*opt2,c=GREEN,s=110,marker='*',depthshade=False,zorder=6,label='Mínimo global')
ax.scatter(*p,c=WHITE,s=80,depthshade=False,zorder=7,label='Parámetros actuales')
for s,c,label in [(1,RED,'Gradiente ∇J'),(-1,GOLD,'Gradiente negativo −∇J')]:
    ax.quiver(*p,*(s*.18*g),color=c,linewidth=2.5,arrow_length_ratio=.27,zorder=8)
    ax.plot([],[],[],color=c,label=label)
ax.set(xlabel='Peso w₁',ylabel='Peso w₂',zlabel='Sesgo b',title='Espacio de parámetros: superficies de nivel')
bounds=np.array([opt2,p,p+.18*g,p-.18*g])
radius=max(np.max(np.abs(bounds-opt2)),np.max(np.sqrt(.18/ev)))+0.12
ax.set_xlim(opt2[0]-radius,opt2[0]+radius); ax.set_ylim(opt2[1]-radius,opt2[1]+radius); ax.set_zlim(opt2[2]-radius,opt2[2]+radius)
ax.set_box_aspect((1,1,1)); ax.view_init(elev=25,azim=azimut); ax.legend(loc='upper left',fontsize=8)
plt.show()
print('Parámetros:',p,'| MSE:',round(loss2(p),5))
print('Gradiente:',g.round(5),'| Norma:',round(np.linalg.norm(g),5))
```

## 15 · ¿Y con millones de parámetros?

La idea es la misma: una derivada por cada parámetro.

| Modelo | Parámetros |
|---|---:|
| Regresión con 1 entrada | 2 |
| Regresión con 2 entradas | 3 |
| Regresión con 30 entradas | 31 |
| Red densa 2 → 4 → 1 | 17 |

En redes neuronales esas derivadas se calculan con retropropagación.

**Código: 15 · Visualizar el crecimiento de parámetros en una red neuronal**

```python
entradas = 2
ocultas = 4
salidas = 1
sizes=[entradas,ocultas,salidas]
ys=[np.linspace(-.9,.9,n) if n>1 else np.array([0.]) for n in sizes]
fig,ax=plt.subplots(figsize=(9,5.5))
for l in range(2):
    for ya in ys[l]:
        for yb in ys[l+1]:
            ax.plot([l,l+1],[ya,yb],c=CYAN,alpha=.36,lw=1.3,zorder=1)
for l,(layer,name) in enumerate(zip(ys,['Entradas','Capa oculta','Salida'])):
    ax.scatter(np.full(len(layer),l),layer,s=260,c=WHITE if l==0 else GREEN if l==2 else CYAN,
               edgecolors='#111820',linewidths=2,zorder=2)
    ax.text(l,1.13,f'{name}\n{len(layer)}',ha='center',color=WHITE,fontsize=12)
p1=(entradas+1)*ocultas; p2=(ocultas+1)*salidas
ax.text(.5,-1.17,f'{entradas}×{ocultas} pesos + {ocultas} sesgos',ha='center',color=CYAN)
ax.text(1.5,-1.17,f'{ocultas}×{salidas} pesos + {salidas} sesgos',ha='center',color=CYAN)
ax.set(xlim=(-.4,2.4),ylim=(-1.35,1.38),title=f'Red densa: {p1+p2} parámetros y {p1+p2} componentes del gradiente')
ax.axis('off')
show()
print('Parámetros capa oculta:',p1,'| capa de salida:',p2,'| total:',p1+p2)
```

## 16 · Resumen y reto

**Aprender es:** predecir → medir la pérdida → calcular el gradiente → actualizar → repetir.

**Reto en parejas (5 a 8 min)**

1. Encuentren dos combinaciones de $w, b$ con distinta pérdida.
2. Comparen una tasa pequeña, media y grande en la iteración 15.
3. ¿Por qué hay tres componentes en el gradiente si solo hay dos entradas?
4. ¿Una pérdida baja garantiza buenas predicciones nuevas?

**Lo que sigue:** SGD y mini-batch, RMSprop, Adam y regularización.

**Lectura:** Raschka, Liu y Mirjalili (2022), *Machine Learning with PyTorch and Scikit-Learn*, capítulo 2.
