#include <algorithm>
#include <cmath>
#include <vector>

// Median in linear time; caller's private scratch storage is permuted.
static double median(std::vector<double>& v) {
    auto middle=v.begin()+v.size()/2;
    std::nth_element(v.begin(),middle,v.end());
    if(v.size()%2) return *middle;
    return (*std::max_element(v.begin(),middle)+*middle)*.5;
}

// Full-sample bisquare IRLS for an intercept and equally spaced time covariate.
// Matches simulation.robust_slope's leverage adjustment, MAD and stopping rule.
extern "C" double slope_full(const double* y,int n,double fs) {
    std::vector<double> t(n),lev(n),residual(n),scratch(n);
    double sum=0,xy=0;
    const double dt=2./(n-1), leverage_coeff=3.*(n-1)/(n+1);
    for(int i=0;i<n;i++) {
        t[i]=i*dt-1;
        lev[i]=1/std::sqrt(1-(1+leverage_coeff*t[i]*t[i])/n);
        sum+=y[i];xy+=t[i]*y[i];
    }
    double a=sum/n,b=leverage_coeff*xy/n;
    for(int iter=0;iter<35;iter++){
        for(int i=0;i<n;i++) scratch[i]=residual[i]=(y[i]-a-b*t[i])*lev[i];
        const double mid=median(scratch);
        for(int i=0;i<n;i++) scratch[i]=std::abs(residual[i]-mid);
        const double sigma=median(scratch)/.67448975;
        if(sigma<1e-14) break;
        double s=0,x=0,xx=0,sy=0,sxy=0;
        const double inv=1/(4.685*sigma);
        for(int i=0;i<n;i++) {
            const double u=residual[i]*inv, w0=std::max(0.,1-u*u),w=w0*w0;
            s+=w; x+=w*t[i]; xx+=w*t[i]*t[i]; sy+=w*y[i];sxy+=w*t[i]*y[i];
        }
        const double nb=(sxy-x*sy/s)/(xx-x*x/s), na=(sy-nb*x)/s;
        const double change=std::max(std::abs(b-nb),std::abs(a-na));
        a=na;b=nb;
        if(change<1e-7*std::max({1.,std::abs(a),std::abs(b)})) break;
    }
    return b*7200*fs/(n-1);
}
