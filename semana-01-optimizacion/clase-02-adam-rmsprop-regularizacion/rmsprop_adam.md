# RMSprop y Adam · Lo esencial

**Machine Learning y Razonamiento Aproximado · Maestría**

Es la continuación de la introducción al gradiente: unos 25 minutos con cinco ideas, ocho gráficas y el mismo ejemplo de precios de viviendas (datos inventados).

Un **optimizador** es la regla que decide cómo cambiar los parámetros a partir del gradiente.

**Cómo trabajar:** ejecuta una sola vez el primer bloque, que prepara todo. Después ejecuta cada bloque en orden y cambia los valores del inicio para ver qué ocurre. Si cambias la configuración de la sección 5, vuelve a ejecutar sus tres gráficas.

**Para ejecutar:** copia cada bloque en orden en una misma sesión o [abre el cuaderno en Colab](https://colab.research.google.com/github/SamuelPe99/ML-Big-Data/blob/main/semana-01-optimizacion/clase-02-adam-rmsprop-regularizacion/01_rmsprop_adam.ipynb).

**Código: Preparación · NumPy y gráficos**

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from IPython.display import display
x=np.linspace(0,1,11)
y=np.array([.67,.52,.80,.96,1.04,1.45,1.32,1.68,1.82,2.04,2.44])
X=np.column_stack([x,np.ones_like(x)])
opt_house=np.linalg.lstsq(X,y,rcond=None)[0]
def house_J(p): return float(np.mean((X@p-y)**2))
def house_g(p): return 2*X.T@(X@p-y)/len(y)
def valley_J(p,c=25): return float(.5*(p[0]**2+c*p[1]**2))
def valley_g(p,c=25): return np.array([p[0],c*p[1]])
plt.style.use('dark_background')
plt.rcParams.update({'figure.facecolor':'#111820','axes.facecolor':'#111820','font.size':11,
 'axes.grid':True,'grid.alpha':.2,'axes.spines.top':False,'axes.spines.right':False,
 'axes.labelcolor':'#e3e9f0','xtick.color':'#cbd5e1','ytick.color':'#cbd5e1','savefig.facecolor':'#111820'})
CYAN='#54c8f5'; GREEN='#50df9b'; GOLD='#ffca59'; RED='#ff8188'; WHITE='#f3f6f9'; PURPLE='#c4a3ff'
COL={'GD':CYAN,'RMSprop':GOLD,'Adam':GREEN}
EPS=1e-8
def run_optimizer(method,p0,J,grad,lr,n,rho=.9,beta1=.9,beta2=.999,eps=EPS):
    assert method in COL and lr>0 and eps>0 and 0<=rho<1 and 0<=beta1<1 and 0<=beta2<1
    p=np.asarray(p0,dtype=float).copy()
    m=np.zeros_like(p); v=np.zeros_like(p)
    P=[p.copy()]; L=[J(p)]; G=[]; M=[]; V=[]; MH=[]; VH=[]; S=[]; E=[]
    for t in range(1,n+1):
        g=grad(p)
        if method=='GD':
            mh=g; vh=np.zeros_like(g); factor=np.full_like(g,lr)
        elif method=='RMSprop':
            v=rho*v+(1-rho)*g*g
            mh=g; vh=v.copy(); factor=lr/(np.sqrt(v)+eps)
        else:
            m=beta1*m+(1-beta1)*g
            v=beta2*v+(1-beta2)*g*g
            mh=m/(1-beta1**t); vh=v/(1-beta2**t)
            factor=lr/(np.sqrt(vh)+eps)
        step=-factor*mh; p=p+step
        G.append(g.copy()); M.append(m.copy()); V.append(v.copy())
        MH.append(mh.copy()); VH.append(vh.copy()); S.append(step.copy()); E.append(factor.copy())
        P.append(p.copy()); L.append(J(p))
    return {k:np.array(a) for k,a in [('p',P),('loss',L),('g',G),('m',M),('v',V),('mhat',MH),('vhat',VH),('step',S),('factor',E)]}
def ema(vals,beta):
    vals=np.asarray(vals,float); acc=np.zeros(vals.shape[1:]); hist=[]
    for g in vals:
        acc=beta*acc+(1-beta)*g; hist.append(acc.copy())
    return np.asarray(hist)
def show(): plt.tight_layout(); plt.show()
def contour(ax,J,center,bounds):
    u,v=np.meshgrid(np.linspace(*bounds[0],100),np.linspace(*bounds[1],100))
    z=np.array([J(p) for p in np.stack([u,v],axis=-1).reshape(-1,2)]).reshape(u.shape)
    low=J(center); high=max(float(z.max()-low),1e-6)
    ax.contour(u,v,z,levels=low+np.geomspace(high/1500,high,21),colors='#7199a8',linewidths=.8,alpha=.65)
    if all(lo<=val<=hi for val,(lo,hi) in zip(center,bounds)): ax.scatter(*center,s=125,marker='*',c=GREEN,zorder=6,label='Mínimo')
def arrow(ax,p,dp,color,label):
    if np.linalg.norm(dp)>1e-12:
        ax.annotate('',xy=p+dp,xytext=p,arrowprops={'arrowstyle':'-|>','color':color,'lw':2.7},zorder=7)
    ax.plot([],[],color=color,lw=2.5,label=label)
def trace_plot(ax,R,method,k=None):
    if k is None: k=len(R['loss'])-1
    P=R['p'][:k+1]
    ax.plot(P[:,0],P[:,1],'-o',color=COL[method],lw=2,ms=3,label=method)
    ax.scatter(*P[-1],s=80,c=COL[method],edgecolors=WHITE,zorder=5)
def show_step(R,t,names=('w','b')):
    j=t-1
    display(pd.DataFrame({'parámetro':names,'θ antes':R['p'][j],'g':R['g'][j],
          'm':R['m'][j],'v':R['v'][j],'m̂ / g':R['mhat'][j],'v̂ / v':R['vhat'][j],
          'factor':R['factor'][j],'Δθ':R['step'][j],'θ después':R['p'][t]}).round(7))
    print(f'Loss antes = {R["loss"][j]:.7f} | Loss después = {R["loss"][t]:.7f}')
def surface3d(a,b,z,labels,title,azimut,center,paths=None):
    pts=np.stack([a,b,z],axis=-1); segs=[]
    for grid in [pts,pts.transpose(1,0,2)]:
        for row in grid[::4]: segs.extend(np.stack([row[:-1],row[1:]],axis=1))
    segs=np.asarray(segs)
    fig=plt.figure(figsize=(9,6.2)); ax=fig.add_subplot(111,projection='3d',computed_zorder=False)
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.set_pane_color((.075,.1,.14,1)); axis._axinfo['grid']['color']=(.5,.6,.7,.2)
    colors=cm.viridis(Normalize(z.min(),z.max())(segs[:,:,2].mean(axis=1)))
    ax.add_collection3d(Line3DCollection(segs,colors=colors,linewidths=.8,zorder=1))
    ax.auto_scale_xyz(a,b,z); ax.scatter(*center,c=GREEN,s=125,marker='*',label='Mínimo',zorder=11)
    if paths:
        P,L,col=paths
        ax.plot(P[:,0],P[:,1],L,color=col,lw=2.7,marker='o',ms=3,zorder=8)
        ax.scatter(*P[0],L[0],c=WHITE,s=80,label='Inicio',zorder=9)
        ax.scatter(*P[-1],L[-1],c=col,s=90,label='Paso seleccionado',zorder=10)
    ax.set(xlabel=labels[0],ylabel=labels[1],zlabel='Loss',title=title)
    ax.view_init(30,azimut); ax.set_box_aspect((1.2,1,.85)); ax.legend(loc='upper left',fontsize=9); plt.show()
print('Listo: 11 ejemplos y simulador GD, RMSprop y Adam.')
```

## 1 · ¿Por qué no basta el descenso del gradiente?

El **descenso del gradiente clásico** (GD) usa el mismo tamaño de paso $`\eta`$, llamado **tasa de aprendizaje**, para todos los parámetros:


```math
\theta_t=\theta_{t-1}-\eta g_t,\qquad g_t=\nabla J(\theta_{t-1})
```


Aquí $`\theta`$ son los parámetros, $`g_t`$ es el gradiente en el paso $`t`$ y $`J`$ es la pérdida.

El problema es que la pérdida puede cambiar mucho más rápido en una dirección que en otra. Lo veremos con un valle alargado:


```math
J(u,v)=\frac{1}{2}(u^2+c\,v^2)
```


Si $`c=25`$, el valle es 25 veces más empinado en $`v`$ que en $`u`$. El punto más bajo está en $`(0,0)`$.

**Observa:** GD puede avanzar en zigzag. Con un paso muy grande no llega, y con uno muy pequeño avanza lento a lo largo del valle. En este ejemplo solo es estable si $`0<\eta<2/c`$.

**Prueba:** cambia `c_gd` de 25 a 1 y luego prueba distintos `eta_gd`.

**Código: 01 · Descenso clásico: el problema del zigzag**

```python
c_gd = 25
eta_gd = 0.07
pasos = 20
Jv=lambda p:valley_J(p,c_gd); gv=lambda p:valley_g(p,c_gd)
R=run_optimizer('GD',[4,.9],Jv,gv,eta_gd,pasos)
fig,ax=plt.subplots(figsize=(9,5))
contour(ax,Jv,np.zeros(2),[(-4.5,4.5),(-1.5,1.5)])
trace_plot(ax,R,'GD'); ax.scatter(4,.9,c=WHITE,s=70,label='Inicio',zorder=6)
ax.set(xlim=(-4.5,4.5),ylim=(-1.5,1.5),xlabel='u',ylabel='v',title='Descenso clásico en el valle estrecho')
ax.legend(); show()
print(f'η = {eta_gd:.3f} | umbral de estabilidad: η < {2/c_gd:.4f}')
print(f'J inicial: {R["loss"][0]:.5g} | J final: {R["loss"][-1]:.5g}')
if np.any(np.abs(R['p'][:,1])>1.5): print('La trayectoria sale de la ventana gráfica.')
```

## 2 · RMSprop: un tamaño de paso para cada parámetro

RMSprop recuerda qué tan grandes han sido los gradientes recientes. Para ello guarda un promedio de los gradientes **al cuadrado**:


```math
v_t=\rho\, v_{t-1}+(1-\rho)\,g_t^2
```



```math
\theta_t=\theta_{t-1}-\eta\,\frac{g_t}{\sqrt{v_t}+\varepsilon}
```


- $`g_t`$: gradiente actual.
- $`v_t`$: memoria del tamaño de los gradientes (empieza en cero).
- $`\rho`$ (rho): cuánto pesa la memoria. Cerca de 1, cambia despacio.
- $`\varepsilon`$ (épsilon): número muy pequeño que evita dividir por cero.

**La idea:** si un parámetro ha tenido gradientes grandes, se divide por un número mayor y su paso se reduce. La dirección la sigue marcando el signo del gradiente.

### 2A · Ver la memoria

Las líneas punteadas son el tamaño de unos gradientes de ejemplo y las continuas, su memoria $`\sqrt{v_t}`$. Cambia `rho_demo` y observa qué pasa cuando los gradientes cambian de tamaño.

**Código: 02 · RMSprop: memoria de gradientes**

```python
rho_demo = 0.90
T=np.arange(1,31)
g_u=np.r_[np.full(10,1.),np.full(10,3.),np.full(10,.5)]
g_v=np.r_[np.full(10,8.),np.full(10,2.),np.full(10,6.)]*((-1.)**T)
G_demo=np.column_stack([g_u,g_v])
V_demo=ema(G_demo**2,rho_demo)
fig,ax=plt.subplots(figsize=(9,4.7))
for j,c,name in [(0,CYAN,'u'),(1,GOLD,'v')]:
    ax.plot(T,np.abs(G_demo[:,j]),ls=':',color=c,alpha=.65,label=f'|g de {name}|')
    ax.plot(T,np.sqrt(V_demo[:,j]),color=c,lw=2.7,label=f'√v de {name}')
ax.set(xlabel='Paso t',ylabel='Magnitud del gradiente',title=f'RMSprop: memoria de la magnitud (ρ={rho_demo:.2f})')
ax.legend(ncol=2); show()
```

### 2B · Un paso con GD y con RMSprop

Partimos del punto $`(4,\,0.8)`$, donde el gradiente es $`(4,\,20)`$. Con $`\eta=0.05`$ y $`\rho=0.9`$:

| Método | Cambio en $`u`$ | Cambio en $`v`$ |
|---|---:|---:|
| GD | −0.200 | −1.000 |
| RMSprop | −0.158 | −0.158 |

GD da un paso cinco veces mayor en $`v`$. RMSprop iguala los dos. Eso no significa que siempre dé pasos más cortos ni que siempre reduzca más la pérdida.

**Prueba:** cambia `rho_paso`, `eta_paso` y el punto de inicio, y compara las flechas con la tabla.

**Código: 03 · Comparar un paso de GD y RMSprop**

```python
u0 = 4.0
v0 = 0.8
eta_paso = 0.05
rho_paso = 0.90
p0=np.array([u0,v0]); RG=run_optimizer('GD',p0,valley_J,valley_g,eta_paso,1)
RR=run_optimizer('RMSprop',p0,valley_J,valley_g,eta_paso,1,rho=rho_paso)
fig,ax=plt.subplots(figsize=(9,5.4))
B=[(-5,5),(min(-3,RG['p'][1,1]-.2),max(2,RG['p'][1,1]+.2))]
contour(ax,valley_J,np.zeros(2),B)
ax.scatter(*p0,s=85,c=WHITE,zorder=8,label='Mismo inicio')
for R,m in [(RG,'GD'),(RR,'RMSprop')]:
    arrow(ax,p0,R['step'][0],COL[m],m); ax.scatter(*R['p'][1],c=COL[m],s=75,zorder=8)
ax.set(xlabel='u',ylabel='v',title='Mismo gradiente, distinto paso')
ax.legend(); ax.set_aspect('equal',adjustable='box'); show()
display(pd.DataFrame({'parámetro':['u','v'],'g':RR['g'][0],'v RMSprop':RR['v'][0],
                      '√v':np.sqrt(RR['v'][0]),'factor RMSprop':RR['factor'][0],
                      'Δθ GD':RG['step'][0],'Δθ RMSprop':RR['step'][0]}).round(6))
print('Loss inicial:',round(RR['loss'][0],5),'| GD:',round(RG['loss'][1],5),'| RMSprop:',round(RR['loss'][1],5))
```

## 3 · Momentum: recordar la dirección

RMSprop recuerda tamaños, pero no hacia dónde apuntaban los gradientes. El **momentum** promedia los gradientes **con su signo**:


```math
m_t=\beta_1 m_{t-1}+(1-\beta_1)\,g_t,\qquad m_0=0
```


Si los gradientes apuntan varias veces al mismo lado, el efecto se mantiene. Si cambian de signo, se compensan entre sí. Funciona como la inercia de una bola que rueda.

**Prueba:** cambia `beta1_demo` ($`\beta_1`$) a 0 y a 0.99. Con mucha memoria la línea es más suave, pero tarda más en reaccionar.

**Código: 04 · Momentum: promedio móvil de la dirección**

```python
beta1_demo = 0.90
T=np.arange(1,31)
g_signed=np.array([2.,1.3,2.4,1.2,2.1,-.3,2.5,-.2,1.9,1.3,1.1,2.2,1.3,.1,1.7,
                   -1.5,-2.,-.7,-2.2,-1.4,-.8,-2.4,-1.1,-1.8,-.9,-1.4,-2.,-1.2,-1.6,-1.1])
m_demo=ema(g_signed,beta1_demo)
fig,ax=plt.subplots(figsize=(9,4.7))
ax.plot(T,g_signed,'-o',c=CYAN,ms=3,alpha=.8,label='Gradiente actual g')
ax.plot(T,m_demo,c=GOLD,lw=3,label='Promedio móvil m')
ax.axhline(0,color=WHITE,alpha=.4); ax.axvline(15.5,color=PURPLE,ls=':',label='Cambio de tendencia')
ax.set(xlabel='Paso t',ylabel='Valor con signo',title=f'Memoria de dirección β₁={beta1_demo:.2f}')
ax.legend(); show()
```

## 4 · Adam: dirección y tamaño a la vez

Adam combina las dos ideas anteriores. Guarda dos memorias por parámetro:


```math
m_t=\beta_1 m_{t-1}+(1-\beta_1)\,g_t
```



```math
v_t=\beta_2 v_{t-1}+(1-\beta_2)\,g_t^2
```


- $`m_t`$: memoria de la **dirección**.
- $`v_t`$: memoria del **tamaño**.

Como las dos empiezan en cero, al principio salen demasiado pequeñas. Adam lo corrige así:


```math
\widehat m_t=\frac{m_t}{1-\beta_1^t},\qquad \widehat v_t=\frac{v_t}{1-\beta_2^t}
```


Con los valores corregidos actualiza:


```math
\theta_t=\theta_{t-1}-\eta\,\frac{\widehat m_t}{\sqrt{\widehat v_t}+\varepsilon}
```


**Primer paso del ejemplo**, con $`g=(4,20)`$, $`\eta=0.05`$, $`\beta_1=0.9`$ y $`\beta_2=0.999`$:

- Memorias: $`m_1=(0.4,\,2)`$ y $`v_1=(0.016,\,0.4)`$.
- Corregidas: $`\widehat m_1=(4,\,20)`$ y $`\widehat v_1=(16,\,400)`$.
- El paso es aproximadamente $`(-0.05,\,-0.05)`$.

**Prueba:** pon `paso_adam` en 1, 10 y 30. Como Adam usa lo acumulado, la pérdida no tiene que bajar en todos los pasos.

**Código: 05 · Adam: cómo se actualiza cada parámetro**

```python
eta_adam = 0.05
beta_1 = 0.90
beta_2 = 0.999
paso_adam = 1
R_adam=run_optimizer('Adam',[4,.8],valley_J,valley_g,eta_adam,100,beta1=beta_1,beta2=beta_2)
j=paso_adam-1; p=R_adam['p'][j]; q=R_adam['p'][j+1]; g=R_adam['g'][j]
fig,ax=plt.subplots(figsize=(9,5.5))
qgd=p-eta_adam*g
pts=np.vstack([p,q,qgd]); margin=max(.04,.12*np.max(np.ptp(pts,axis=0)))
span=max(.12,np.max(np.ptp(pts,axis=0))+2*margin); mid=(pts.min(axis=0)+pts.max(axis=0))/2
B=[(mid[0]-span/2,mid[0]+span/2),(mid[1]-span/2,mid[1]+span/2)]
contour(ax,valley_J,np.zeros(2),B)
ax.scatter(*p,c=WHITE,s=80,zorder=8,label='θ antes')
arrow(ax,p,qgd-p,CYAN,'GD hipotético desde θ antes')
arrow(ax,p,q-p,GOLD,'Paso Adam real')
ax.scatter(*q,c=GOLD,s=65,zorder=8); ax.scatter(*qgd,c=CYAN,s=65,zorder=8)
ax.set(xlim=B[0],ylim=B[1],xlabel='u',ylabel='v',title=f'Adam · paso {paso_adam}: ampliación local')
ax.set_aspect('equal',adjustable='box'); ax.legend(loc='best',fontsize=9); show()
show_step(R_adam,paso_adam,('u','v'))
```

## 5 · Comparación en el modelo de viviendas

Volvemos a los 11 ejemplos de tamaño y precio. Entrenamos **la misma recta** $`\hat y=wx+b`$ con el error cuadrático medio:


```math
J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(wx_i+b-y_i)^2
```


Los tres métodos usan los mismos datos, el mismo inicio y el mismo número de pasos. Usar la misma tasa no significa dar pasos iguales, y ningún método es el mejor en todos los casos.

### Configuración compartida

Cambia los valores iniciales, las tasas o las memorias, elige la iteración (número de pasos) y ejecuta las tres gráficas siguientes en orden.

**Código: Configuración de la comparación**

```python
w_inicio = 0.4
b_inicio = 0.3
eta_GD = 0.05
eta_RMSprop = 0.05
eta_Adam = 0.05
rho_house = 0.90
beta1_house = 0.90
beta2_house = 0.999
iteracion = 25
pstart=np.array([w_inicio,b_inicio]); rates={'GD':eta_GD,'RMSprop':eta_RMSprop,'Adam':eta_Adam}
house_runs={m:run_optimizer(m,pstart,house_J,house_g,rates[m],150,rho_house,beta1_house,beta2_house) for m in COL}
print(f'Mínimo global de entrenamiento (referencia): {house_J(opt_house):.6f}')
display(pd.DataFrame([{'Método':m,'η':rates[m],'w':R['p'][iteracion,0],'b':R['p'][iteracion,1],
                       'MSE':R['loss'][iteracion]} for m,R in house_runs.items()]).round(6))
```

### 5A · La recta aprendida

Compara la recta de cada método con la inicial y con la mejor recta posible.

**Código: 06 · Modelo de predicción**

```python
fig,ax=plt.subplots(figsize=(9,5.2))
ax.scatter(x,y,s=65,color=WHITE,edgecolor='#111820',zorder=7,label='Datos simulados')
ax.plot(x,X@pstart,color=PURPLE,ls=':',lw=2,label='Modelo inicial')
ax.plot(x,X@opt_house,color=WHITE,ls='--',alpha=.7,label='Óptimo de entrenamiento')
for method,R in house_runs.items(): ax.plot(x,X@R['p'][iteracion],color=COL[method],lw=2.5,label=method)
ax.set(xlabel='Tamaño normalizado (0 = 40 m², 1 = 160 m²)',ylabel='Precio (× 100 000 USD)',
       title=f'Ajuste tras {iteracion} actualizaciones')
ax.legend(loc='upper left',ncol=2,fontsize=9); show()
```

### 5B · El recorrido sobre la pérdida

Cada punto del recorrido es una pareja $`(w,b)`$ y su altura es la pérdida. Elige el método en `metodo_3D` y gira la vista con `azimut_3D`.

**Código: 07 · Trayectoria en la función de pérdida**

```python
metodo_3D = 'Adam'
azimut_3D = -130
R=house_runs[metodo_3D]; P=R['p'][:iteracion+1]
wa,ba=np.meshgrid(np.linspace(min(-.8,P[:,0].min()-.3),max(3.8,P[:,0].max()+.3),72),
                   np.linspace(min(-.7,P[:,1].min()-.3),max(1.9,P[:,1].max()+.3),72))
z=np.mean((wa[...,None]*x+ba[...,None]-y)**2,axis=-1)
surface3d(wa,ba,z,('Peso w','Sesgo b'),f'{metodo_3D}: trayectoria sobre el MSE',azimut_3D,(*opt_house,house_J(opt_house)),
          (P,R['loss'][:iteracion+1],COL[metodo_3D]))
```

### 5C · Cómo baja la pérdida

Compara cuántos pasos necesita cada método. Una pérdida baja en el entrenamiento no garantiza buenas predicciones con datos nuevos.

**Código: 08 · Comparar GD, RMSprop y Adam**

```python
fig,ax=plt.subplots(figsize=(9,4.8))
for m,R in house_runs.items():
    ax.plot(np.arange(iteracion+1),R['loss'][:iteracion+1],color=COL[m],lw=2.6,label=f'{m} · η={rates[m]:.3f}')
    ax.scatter(iteracion,R['loss'][iteracion],c=COL[m],s=55,zorder=6)
ax.axhline(house_J(opt_house),color=WHITE,ls='--',alpha=.7,label='Mínimo de entrenamiento')
ax.set(xlabel='Actualización',ylabel='MSE',title='Misma pérdida; diferentes optimizadores',xlim=(-.5,max(1,iteracion+.5)))
ax.legend(); show()
```

## Conclusión

| Método | Qué información usa |
|---|---|
| GD | El gradiente actual y una tasa fija |
| RMSprop | El gradiente actual y la memoria de su tamaño |
| Adam | La memoria de la dirección y la del tamaño, corregidas |

**Pregunta:** ¿qué pasa si aumentas la tasa de Adam? ¿Por qué no se puede decir que siempre sea mejor? Prueben con 10, 25 y 80 pasos y comparen la pérdida.

En librerías como PyTorch estos métodos ya vienen programados (`SGD`, `RMSprop` y `Adam`), así que no hay que calcularlos a mano.

**Siguiente tema:** la regularización, que cambia lo que se minimiza.

**Fuentes:** [artículo original de Adam](https://arxiv.org/abs/1412.6980) · [RMSprop en PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.optim.RMSprop.html) · [Adam en PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)
