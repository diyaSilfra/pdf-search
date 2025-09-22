class ViewSDKClient {
  constructor() {
    this.readyPromise = new Promise((resolve) => {
      if (window.AdobeDC) {
        resolve();
      } else {
        document.addEventListener("adobe_dc_view_sdk.ready", () => {
          resolve();
        });
      }
    });
    this.adobeDCView = undefined;
  }

  ready() {
    return this.readyPromise;
  }

  destroy() {
    if (this.adobeDCView) {
      try {
        const containers = document.querySelectorAll('[id*="adobe-dc-view"]');
        containers.forEach((container) => {
          if (container.parentNode) {
            container.parentNode.removeChild(container);
          }
        });
        this.adobeDCView = undefined;
        console.log("Adobe DC View instance destroyed");
      } catch (error) {
        console.log("Error destroying Adobe DC View:", error);
      }
    }
  }

  async previewFile(divId, viewerConfig, url) {
    this.destroy();

    const targetDiv = document.getElementById(divId);
    if (targetDiv) {
      targetDiv.innerHTML = "";
    }

    const config = {
      // clientId: "9dbb2af2b41a4844b52979f38c0e72fd", //silfratech.in
      clientId: "8cb2fa684d824d61b38b2e59255a12da", // localhost
      divId: divId,
    };

    this.adobeDCView = new window.AdobeDC.View(config);

    let filename = url.split("/");
    const previewFilePromise = this.adobeDCView.previewFile(
      {
        content: {
          location: {
            url: url,
          },
        },
        metaData: {
          fileName: filename[filename.length - 1],
        },
      },
      viewerConfig
    );

    return previewFilePromise;
  }
}
