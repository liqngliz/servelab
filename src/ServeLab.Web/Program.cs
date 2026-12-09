using Microsoft.AspNetCore.Components.Web;
using Microsoft.AspNetCore.Components.WebAssembly.Hosting;
using ServeLab.Pipeline;
using ServeLab.Web;

var builder = WebAssemblyHostBuilder.CreateDefault(args);
builder.RootComponents.Add<App>("#app");
builder.RootComponents.Add<HeadOutlet>("head::after");

builder.Services.AddScoped(sp => new HttpClient { BaseAddress = new Uri(builder.HostEnvironment.BaseAddress) });
builder.Services.AddScoped<IServeAnalysisPipeline, StubServeAnalysisPipeline>();
builder.Services.AddScoped<IServeDetector, StubServeAnalysisPipeline>();

await builder.Build().RunAsync();
