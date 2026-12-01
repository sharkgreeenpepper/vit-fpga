#include "hg_config.h"

int main(){
 for(int mode=0;mode<4;++mode){
  int a[HG_M][HG_K],b[HG_K][HG_N];
  hls::stream<input_vec> as;
  hls::stream<weight_vec> bs;
  hls::stream<output_vec> cs;
  for(int i=0;i<HG_M;++i)for(int k=0;k<HG_K;++k)a[i][k]=mode==0?0:mode==1?-128:mode==2?127:((i*HG_K+k)*17%256)-128;
  for(int k=0;k<HG_K;++k)for(int j=0;j<HG_N;++j)b[k][j]=mode<3?-128:((k*HG_N+j)*29%256)-128;
  for(int i=0;i<HG_M;++i)for(int k=0;k<HG_K;k+=HG_P){input_vec v;for(int x=0;x<HG_P;++x)v[x]=a[i][k+x];as.write(v);}
  for(int j=0;j<HG_N;j+=HG_P)for(int k=0;k<HG_K;k+=HG_P){weight_vec v;for(int y=0;y<HG_P;++y)for(int x=0;x<HG_P;++x)v[y*HG_P+x]=b[k+x][j+y];bs.write(v);}
  hg_top(as,bs,cs);
  for(int i=0;i<HG_M;++i)for(int j=0;j<HG_N;j+=HG_P){auto v=cs.read();for(int y=0;y<HG_P;++y){long long ref=0;for(int k=0;k<HG_K;++k)ref+=(long long)a[i][k]*b[k][j+y];if(v[y].to_int64()!=ref)return 1;}}
  if(!as.empty()||!bs.empty()||!cs.empty())return 2;
 }
 std::cout<<"HG_MATMUL_PASS"<<std::endl;return 0;
}
